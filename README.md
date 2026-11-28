# QuantHedge

A Python backtest for a bank hedging one short put. It uses only the standard library (Python 3.9+).

## Run the VTI example

The included example has two synthetic closes, 100 and 80, and a zero cash rate.

```sh
python3 backtest_hedges.py VTI example.csv --sessions 1
```

The unhedged bank loses $1.80. The quarter-unit short earns $5 on the hedge, pays $0.225 in fees, and ends with a $2.975 profit including the premium and payout.

For a historical replay, run `python3 backtest_hedges.py VTI vti.csv` on a longer file. Supply one row per trading day, oldest first, with positive split-adjusted closes that exclude distributions. The optional `distribution` column is cash per share on the ex-date and defaults to zero. The optional `rate` column is the annual continuously compounded cash rate from that close to the next, in decimal form. It defaults to 0.0371.

Each rolling window starts at a reference level of 100 and spans 251 trading intervals by default. All strategies see the same windows. The summary gives each window equal weight and uses population variance. Its score and required premium describe the supplied paths. Historical returns can include a market risk premium, so a project pricing estimate requires paths with the stipulated expected total return.

## Compare the four hedges

```sh
python3 backtest_hedges.py VTI data/vti.csv --compare-hedges --band-width 0.05
python3 -m unittest -v
```

Use `GLD data/gld.csv` or `XLK data/xlk.csv` for the other funds. Cash only, fixed-band delta, fixed-band minimum variance, and adaptive-band delta replay identical windows with a single holder rule. Each band keeps the current holding inside its bounds and trades to the nearest edge outside. The half-width defaults to 0.05 reference units. A zero width rebalances to the target daily. The adaptive half-width multiplies the base by one plus the fraction of sessions elapsed plus the fraction of the way from 100 to the barrier, with the latter clipped to [0, 1].

The holder exercises at the first eligible close with positive intrinsic value at least as large as modeled continuation value. The put model uses a 0.25-point grid, three outcomes per session and 252 equal steps per year. It checks knock-out at each close. Delta uses neighboring live values. The minimum-variance target is the slope of next-close liability on next-close fund gain including distributions.

The replay prints one calibration per start year and skips years without five years of prior history. At the last close of the previous year, it measures annualized volatility from five years of daily total returns and annual distribution yield from the last twelve months' cash distributions divided by that close. It freezes both estimates and the prevailing cash rate for that year's contracts. The model spreads distributions across sessions. The historical cash account uses actual distributions, dates, and rates.

## Download the project data

The optional data tools use Python 3.12+. From the repo root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt
python download_market_history.py
python backtest_hedges.py VTI data/vti.csv
python trailing_volatility_and_correlation.py --as-of 2026-11-19
```

The download writes one CSV per fund under `data/`, ending at the November 19, 2026 close. XLK starts December 22, 1998, VTI starts June 15, 2001, and GLD starts November 18, 2004. Prices use Yahoo's split-adjusted `Close`. Cash dividends and capital-gain distributions are included once on the ex-date. [Yahoo ETF history](https://finance.yahoo.com/quote/VTI/history/)

For historical replays, the cash proxy uses the previous federal business day's DFF fixing, carried forward on holidays. For a decimal quote `q` and `d` calendar days to the next close, the CSV rate is `365/d * log1p(q*d/360)`. The final rate is blank because that row ends the last interval. The November 2026 pricing contract uses the stipulated 3.71% rate. [FRED DFF](https://fred.stlouisfed.org/series/DFF) · [New York Fed publication schedule](https://www.newyorkfed.org/markets/reference-rates/effr)

`trailing_volatility_and_correlation.py` aligns the three funds on shared sessions. For the selected close, it reports annualized volatility and correlations of daily total returns over trailing five- and ten-year windows. Use a historical contract's start date to compare both estimates using only information through that close. Both windows are available from November 2014 onward on trading days with ten full years of history.

## Add a strategy

In `hedge_and_exercise_rules.py`, write a function taking `(state, position)` and returning the desired holding in reference units. Negative holdings are short. For example, `return position` keeps the existing hedge without a fee. The state contains the date, levels observed through the current close, sessions remaining, and contract terms. Add the function to the comparison in `backtest_hedges.py`, or call `backtest(bars, contract, strategy)` directly on one complete path.

The default holder waits until expiry. To test early exercise, pass a function such as `exercise=lambda state: state.levels[-1] <= 80` to each backtest. The engine checks the knock-out first, closes the hedge on termination, and discounts the final cash to the start date. Change premiums, barriers, strike, fees, cash rate, horizon, risk aversion, and example hedge size in `contract_terms_and_assumptions.py`.
