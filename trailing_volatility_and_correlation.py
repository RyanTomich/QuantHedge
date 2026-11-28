"""Compare trailing five- and ten-year estimates at a historical close."""

import argparse
from math import sqrt
from pathlib import Path

import pandas as pd

from contract_terms_and_assumptions import CONTRACTS


def daily_returns(directory):
    returns = {}
    for fund in CONTRACTS:
        bars = pd.read_csv(directory / f"{fund.lower()}.csv", index_col="date", parse_dates=["date"])
        returns[fund] = (bars["close"] + bars["distribution"]) / bars["close"].shift() - 1
    return pd.concat(returns, axis=1, join="inner")


def trailing_estimates(returns, as_of, years):
    start = as_of - pd.DateOffset(years=years)
    if as_of not in returns.index or start < returns.index.min():
        raise ValueError(f"Need {years} years of shared history through the {as_of.date()} close")
    sample = returns.loc[(returns.index > start) & (returns.index <= as_of)]
    return sample.std() * sqrt(252), sample.corr()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp, default=pd.Timestamp("2026-11-19"))
    parser.add_argument("--directory", type=Path, default=Path("data"))
    args = parser.parse_args()
    returns = daily_returns(args.directory)
    for years in (5, 10):
        vol, corr = trailing_estimates(returns, args.as_of, years)
        print(f"{years} years through {args.as_of.date()}\nAnnualized volatility")
        print(vol.to_string(float_format="{:.2%}".format))
        print("Correlation")
        print(corr.to_string(float_format="{:.3f}".format))
