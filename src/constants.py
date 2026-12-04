from dataclasses import dataclass


@dataclass(frozen=True)
class Contract:
    barrier: float
    premium: float
    strike: float = 85.0


CONTRACTS = {
    "VTI": Contract(barrier=112, premium=3.20),
    "GLD": Contract(barrier=114, premium=3.04),
    "XLK": Contract(barrier=118, premium=6.43),
}
START_LEVEL = 100.0
SESSIONS = 251
ANNUAL_RATE = 0.0371
TRADING_FEE = 0.005
RISK_AVERSION = 0.2
SHORT_UNITS = 0.25
EIGHTH_SHORT_UNITS = 0.125
WEEKLY_REVIEW_SESSIONS = 5
