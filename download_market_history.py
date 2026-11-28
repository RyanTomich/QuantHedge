"""Download the ETF histories used by the November 2026 project."""

import argparse
from math import isfinite, log1p
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yfinance as yf
from pandas.tseries.holiday import USFederalHolidayCalendar

from contract_terms_and_assumptions import CONTRACTS


CUTOFF = pd.Timestamp("2026-11-19")
FIRST_CLOSE = {"VTI": "2001-06-15", "GLD": "2004-11-18", "XLK": "1998-12-22"}
TRADE_DATE_PRICE = {"VTI": 352.41, "GLD": 335.18, "XLK": 160.69}


def cash_quotes():
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF&cosd=1998-12-01&coed=2026-11-19"
    rates = pd.read_csv(url, index_col=0, parse_dates=[0], na_values=".")["DFF"]
    if rates.index.max() < CUTOFF:
        raise ValueError("FRED history ends before the project cutoff")
    # Use the previous business day's fixing, published the following morning.
    holidays = USFederalHolidayCalendar().holidays(rates.index.min(), CUTOFF)
    business_days = pd.bdate_range(rates.index.min(), CUTOFF).difference(holidays)
    return rates.reindex(business_days).shift(1) / 100


def fund_history(fund, quotes):
    end = (CUTOFF + pd.Timedelta(days=1)).date().isoformat()
    history = yf.Ticker(fund).history(
        start="1990-01-01", end=end, interval="1d", auto_adjust=False, actions=True, keepna=True
    )
    if history.empty:
        raise ValueError(f"{fund}: Yahoo returned no prices")
    history.index = history.index.tz_convert("America/New_York").tz_localize(None).normalize()
    bars = pd.DataFrame({
        "close": history["Close"],
        "distribution": history["Dividends"] + history.get("Capital Gains", 0),
    }).sort_index()
    dates = bars.index
    if dates.has_duplicates or dates[0] != pd.Timestamp(FIRST_CLOSE[fund]) or dates[-1] != CUTOFF:
        raise ValueError(f"{fund}: duplicate dates or incomplete Yahoo history")
    if round(bars["close"].iloc[-1], 2) != TRADE_DATE_PRICE[fund]:
        raise ValueError(f"{fund}: trade-date close disagrees with the project brief")
    if not bars.map(isfinite).all().all() or (bars["close"] <= 0).any():
        raise ValueError(f"{fund}: invalid price or distribution")

    days = dates.to_series().diff().shift(-1).dt.days
    # The final close has no outgoing interval, so its rate is unused.
    rate = quotes.reindex(dates, method="ffill")
    bars["rate"] = (rate * days / 360).map(log1p) * 365 / days
    if bars["rate"].iloc[:-1].isna().any():
        raise ValueError(f"{fund}: missing historical cash rate")
    return bars


def download(directory):
    quotes = cash_quotes()
    funds = {fund: fund_history(fund, quotes) for fund in CONTRACTS}
    sessions = funds["XLK"].index  # XLK spans the full history of all three funds.
    for fund, bars in funds.items():
        if not bars.index.equals(sessions[sessions >= bars.index[0]]):
            raise ValueError(f"{fund}: trading dates disagree across funds")
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as staging:
        for fund, bars in funds.items():
            path = Path(staging) / f"{fund.lower()}.csv"
            bars.to_csv(path, index_label="date", date_format="%Y-%m-%d")
        for path in sorted(Path(staging).iterdir()):
            path.replace(directory / path.name)
    for fund, bars in funds.items():
        print(f"{fund}  {len(bars)} sessions  {bars.index[0].date()} to {CUTOFF.date()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    download(parser.parse_args().directory)
