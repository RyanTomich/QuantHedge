# QuantHedge

A Python backtest for a bank hedging one short put. Backtests use NumPy, SciPy, and arch. Figure generation also uses Matplotlib.

## Run a historical backtest

From the repository root, set up a Python 3.10+ environment (3.12+ if downloading data). With the fund histories in `data/`, run the VTI replay.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/requirements.txt
python -m benchmark.backtest_hedges VTI data/vti.csv
```

Supply one row per trading day, oldest first, with positive split-adjusted closes that exclude distributions. The optional `distribution` column is cash per share on the ex-date and defaults to zero. The optional `rate` column is the annual continuously compounded cash rate from that close to the next, in decimal form. It defaults to 0.0371.

Each rolling window starts at a reference level of 100 and spans 251 trading intervals by default. All strategies see the same windows. The summary gives each window equal weight and uses population variance. Its objective and required premium describe the supplied paths. Historical returns can include a market risk premium, so a project pricing estimate requires paths with the stipulated expected total return.

## Run a forward simulation

From the same environment, run the twelve default hedges on 10,000 independent paths for one fund. The default seed is 42. Use `--paths` and `--seed` to change either setting.

```sh
python -m benchmark.simulate_hedges VTI data/vti.csv
```

To build and replay only selected hedges, use `--strategies`. For example, `python -m benchmark.simulate_hedges VTI data/vti.csv --paths 100 --strategies unhedged delta_band` compares two hedges on the same 100 paths. The comparison CSV ranks the selected strategies by objective.

Each path starts at 100 on November 19, 2026 and ends at the November 19, 2027 close. Five years of daily log total returns through that close jointly fit a GARCH-in-Mean return and a GJR-GARCH(1,1) variance with standardized Student-t innovations. The historical conditional mean is an intercept plus a fitted multiple of next-session variance. The joint fit bounds the variance-in-mean coefficient at ±5 in decimal units. At 10% daily volatility the variance contribution to expected log return is at most 5% in magnitude. A return surprise updates variance once per trading session, with a separately fitted coefficient for negative surprises. The run snapshot records coefficients in decimal daily units and the one-session real-world mean log-return forecast.

Forward prices compound geometrically. Both simulation and pricing use the same 32 weighted shocks, obtained by integrating the fitted t density through ±8 standardized units and rescaling to unit variance. Exponentiating an unrestricted t shock has infinite mean. For each variance state the code divides exponential growth by its weighted mean, then applies the stipulated 3.71% carry. The cash distribution is a fraction of the next close based on the prior twelve months’ distributions divided by the trade-date close. This gives the required expected total growth on every interval. Cash and distributions accrue on actual days divided by 365, including weekends. The 251 intervals follow the [NYSE session calendar](https://ir.theice.com/press/news-details/2025/NYSE-Group-Announces-2026-2027-and-2028-Holiday-and-Early-Closings-Calendar/default.aspx).

All hedges see the same closes and use the existing daily put model for hedge targets and holder exercise. Under `runs/simulation/`, each run saves `strategy_comparison.csv` ranked by lowest objective L. Compare mean fees, discounted P&L, its standard deviation, and mean P&L in the worst 5% of paths to see what each hedge costs and protects. The required premium equals the paid premium plus L. Match strategies by `path_id` in `path_outcomes.csv` to inspect a particular outcome. The snapshot records the seed, calibration inputs, data fingerprint, and code.

## Validate the market model

Run `python -m benchmark.validate_market` from the repository root. It checks held-out daily variance forecasts using mean QLIKE (log forecast variance plus squared surprise divided by forecast variance), counts breaches of the fitted real-world 1% return quantile, and replays the weekly minimum-variance hedge on complete held-out contracts. It also doubles the shock and variance resolutions for the inception put and measures worst-5% hedge P&L at cutoffs of 6, 8 and 10 on matched random uniforms. The default sensitivity sample is 2,000 paths per fund with seed 42.

## Save a historical benchmark run

Every successful benchmark saves a timestamped folder under `runs/` and prints the path to `strategy_comparison.csv`. Open that CSV for the full-precision comparison table, with one row per selected strategy. The default title is the fund followed by “historical replay”. To name an experiment, pass `--title`.

```sh
python3 -m benchmark.backtest_hedges VTI data/vti.csv --title "VTI baseline"
```

`runs/` is a local archive ignored by Git. Each folder contains the following standalone research outputs.

- `strategy_comparison.csv` gives each strategy's fees, mean and standard deviation of discounted P&L (W), objective L, paid and historical required premiums, loss frequency, fifth percentile of W, and mean W of the worst 5% of windows. L is −mean(W) + 0.1 × variance(W), and the historical required premium is the paid premium plus L. The percentile uses linear interpolation. The tail mean takes the lowest 5% of observations, rounding the count up.
- `window_outcomes.csv` gives the contract start and settlement dates, exit reason, fees, W, and premium-excluded P&L (X = W − P) for each strategy and window. Both CSVs include the fund, horizon, sample dates, exercise rule, and strategy settings. Monetary columns are in dollars per contract.
- `snapshot/` holds the calculation code and dependency requirements. Its `run.json` records the settings, annual calibrations, start time, Python, NumPy, SciPy and arch versions, and input CSV path and SHA-256 checksum.

## Generate report figures

From the repository root, pass one or more completed historical run directories to the renderer. To render every local historical run, use the timestamp prefix.

```sh
python -m pip install -r report/figures/requirements.txt
python -m report.figures runs/20*/
```

The renderer reads saved CSVs and, for combined books, `snapshot/run.json`. It writes PNGs directly to `report/figures/` as `<run-directory>__<figure-name>.png`. Rendering the same run refreshes its figures.

A single-ETF run produces five figures covering the pricing score, mean and standard deviation of discounted final wealth, its distribution and lower tail, premium-excluded P&L by opening date, and discounted final wealth and cumulative trading fees by settlement type. A three-contract book run shows the distribution of discounted final book wealth, contributions to the required book premium, and each leg’s premium-excluded P&L on the selected book’s worst opening date.

The shared Matplotlib defaults live in `report/figures/style.py`. The pricing score chart uses a 3.5-inch column. Multi-panel charts and charts with long legends use the 7.16-inch full text width. Include each PNG at `width=\linewidth` in the corresponding LaTeX `figure` or `figure*` environment. Put the ETF, sample period, and relevant run settings in the caption. For the pricing score chart, specify that lower values are better.

New plots should use `save_figures` with a drawing function, a width constant, a height in inches, and the drawing arguments. It applies the same 8-point ticks and legends, 9-point axis labels, and white background, then exports a 600-dpi PNG. Use the shared strategy colors and line patterns across comparisons.

## Choose strategies

Omit `--strategies` to run the twelve default policies. The fixed shorts hold 0.25 units short (`fixed_short`) or 0.125 units short (`fixed_eighth_short`) from inception to settlement. The four policies with a configurable band are `delta_band`, `minimum_variance_band`, `adaptive_delta_band`, and `weekly_minimum_variance_band`. Use `unhedged` for cash only. To choose a subset, pass the names in the order you want the results.

```sh
python3 -m benchmark.backtest_hedges VTI data/vti.csv --strategies fixed_short fixed_eighth_short
python3 -m benchmark.backtest_hedges VTI data/vti.csv \
  --strategies minimum_variance_band weekly_minimum_variance_band --title "VTI band comparison"
python3 -m unittest -v
```

Use `GLD data/gld.csv` or `XLK data/xlk.csv` for the other funds. Every selection uses the same calibrated windows and holder rule. The weekly policy reviews the minimum-variance target at inception and every fifth trading session thereafter. The other bands review daily. On a review close, a band keeps a holding inside its bounds and trades to the nearest edge outside. The `--band-width` half-width defaults to 0.05 reference units. A zero width trades to the target on each review. Every policy liquidates on the settlement close. The adaptive half-width multiplies the base by one plus the fraction of sessions elapsed plus the fraction of the way from 100 to the barrier, with the latter clipped to [0, 1].

The dynamic programming hedge (`dp_hedge`) works backward from expiry on the same price grid. At each live close it chooses from nine positions, from zero to one unit short in steps of 0.125. It minimizes expected trading fees, including liquidation, plus the sum of one-session hedge-error variance penalties, with all cash flows discounted to inception. The backtest reports the strategy’s realized terminal mean–variance score alongside the other hedges.

The original wealth-grid solver is available with `--strategies terminal_mean_variance` for reproducing earlier comparisons. Its coarse-grid target search produced invalid squared-error estimates in the GARCH study. It chooses among the same nine holdings using the terminal P&L objective. It fixes a quadratic wealth target at inception and selects later trades using pre-trade cash, the fund level, and the inherited holding. The numerical policy includes next-session variance and uses a one-point spot spacing, with the opening level, strike, and last live price included explicitly. Its wealth grid has $0.50 spacing around the target and wider spacing in the tails. It interpolates continuation values during the backward solve and takes the nearest stored action during replay. Building the grid adds setup time once per calibration.

`settlement_cost_hedge` balances one-session hedge-error variance against the fee to trade today and the expected fee to liquidate at the next close. It sums the shared market model’s weighted next-close outcomes over exercise, continuation, and knock-out. The resulting band is determined by the contract and the fees. For a controlled comparison, construct `SettlementCostHedge(model, include_settlement=False)` to omit the anticipated liquidation fee from the decision. The account still pays all actual fees.

Three further hedges run in the standard comparison. Each uses the same exercise policy and pays 50 basis points per trade, including liquidation.

| Strategy | Decision rule |
|---|---|
| `terminal_rollout` | At inception set the wealth target to the baseline DP's expected discounted terminal wealth plus $5. At each live close, evaluate all nine holdings using the first two moments of terminal wealth if the DP takes over at the following close. Choose the holding with the smallest expected squared distance to the target. The moments use alternate price and variance nodes of the holder grid, plus its endpoints, strike and opening state. |
| `settlement_horizon` | Compare 5, 10 and 21 sessions on 4,096 common training paths per calibration. Freeze the period with the lowest required premium. At each review balance the variance of hedge gains, their covariance with the option, the entry fee and the expected fee on actual settlement. Hold until the next review or settlement. |
| `dp_weekly_blend` | Track the DP and weekly minimum-variance holdings separately. Trade their midpoint, clipped to the interval from one unit short to flat. The account pays fees on its net trade. |

The single-fund simulation also writes `paired_vs_dp.csv` when DP is selected. It reports each strategy's change in required premium on the same paths and an approximate 95% Monte Carlo interval. The loss is $L=-E[W]+0.1\operatorname{Var}(W)$ and the required premium is $P^*=P+L$. Historical replays use the same score on the realized windows. Use `--first-year 2022` to limit the opening dates while retaining the earlier observations needed to fit the market.

The holder exercises at the first eligible close with positive intrinsic value at least as large as modeled continuation value. The put model uses a 0.25-point spot grid and 81 logarithmically spaced variance nodes plus the calibration forecast. Continuation values use bilinear interpolation with endpoint variance values outside the grid. Forward policy tables use the contract calendar. Historical policy tables use 252 equal carry intervals per year so windows in one calibration cohort can share a policy. It checks knock-out at each close. Delta uses neighboring live values. The minimum-variance target is the slope of next-close liability on next-close fund gain including distributions.

The replay records each start year's calibration and window count in `snapshot/run.json` and skips years without five years of prior history. At the last close of the previous year, it fits the joint return and variance model and estimates the annual distribution yield. Coefficients, yield and the policy cash rate are fixed for that cohort. The variance used at opening and each later hedge decision is filtered through the observed close. The model spreads distributions across sessions. The historical cash account uses actual distributions, dates, and rates.

## Replay the combined book

Choose one hedge each for VTI, GLD and XLK in a JSON file. The example below runs one contract per fund and compares the chosen hedges with leaving all three contracts unhedged.

```sh
python -m benchmark.combined_book --config benchmark/example_book.json --title "Example combined book"
```

Use `benchmark/example_book.json` as a starting point for your selections. Each fund requires a `strategy`. Band strategies accept an optional `band_width` (default 0.05). The CLI reads `vti.csv`, `gld.csv` and `xlk.csv` from `--data-dir` (default `data/`) and uses `--sessions` (default 251) for all three legs.

Each fund uses its full available calibration history. The book pairs eligible contracts by start date on a common trading calendar. Each leg can settle on its own date. For each matched window, the book sums the three fees and the three discounted P&Ls. The historical required premium is the $12.67 received plus the book objective. The cushion is the amount received less that required premium. The project's forward pricing decision requires a separate evaluation under its stipulated expected returns.

The command prints the path to `book_summary.csv`, which compares both books in dollars per three-contract book. `book_outcomes.csv` gives every matched start, each leg's hedge, P&L, fees, settlement date and exit reason, and the book totals. Each run saves the exact input config as `book.json` and the effective settings, data fingerprints, per-fund calibrations, and source in `snapshot/`.

## Price the book under joint selloffs

```sh
python -m benchmark.robust_book --config benchmark/example_book.json --data-dir data --paths 10000 --seed 42
```

The command replays the configured hedges on joint forward paths with the same per-fund geometric GARCH marginals. A Gaussian copula and a Student-t copula use the same correlation matrix inferred from five years of aligned total returns through the trade date. Four degrees of freedom is a fixed joint-tail stress assumption. Each leg trades and settles on its own contract terms.

In the saved `book_summary.csv`, each scenario’s required premium equals the three standalone premiums plus the three pairwise covariance adjustments. The robust row takes the larger estimated book premium and reports its cushion against $12.67. The standalone estimates can differ by Monte Carlo sampling error even though their model distributions are identical. The snapshot records the seed, copied configuration, input fingerprints, calibrations, Kendall correlations, and copula parameters.

### Select the three book hedges

```sh
python -m benchmark.robust_book --config benchmark/example_book.json --select-hedges --paths 16384 --seed 527618
python -m benchmark.combined_book --config benchmark/example_book.json --select-hedges --first-year 2022
```

Selection adds each configured leg to a short menu of cash, DP, weekly minimum variance, terminal rollout, settlement horizon and the DP–weekly blend. A configured band keeps its specified width. The additional weekly and blend candidates use the standard 0.05 half-width. Each candidate trades once per path. The selector compares combinations using the standalone premiums and the three pairwise covariance adjustments.

The forward table gives the configured, independently selected and jointly selected books under both dependence models. Independent selection minimizes the pooled standalone premium of each leg. Joint selection minimizes the larger of the two total premiums. Standalone estimates and mean fees are averaged over the common marginal laws. Dependence enters each scenario through its own covariance estimates. The robust row repeats the more expensive scenario. Paired intervals compare each scenario with independently selecting the legs, conditional on the calibration. `selected_book.json` can be passed to the existing fixed-book commands.

Selection uses 4,096 training paths per dependence model. Training, horizon selection and forward scoring use separate random streams. The run snapshot records the candidate menu, training scores, seeds, selected periods and choices. Historical selection repeats the training using market data through the preceding year-end and evaluates those choices on that year's subsequent openings. The path output identifies the actual hedge on each leg.

## Download the project data

The optional data tools use Python 3.12+. From the repo root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r data/requirements-data.txt
python -m pip install -r benchmark/requirements.txt
python -m data.download_market_history
python -m benchmark.backtest_hedges VTI data/vti.csv
python -m data.trailing_volatility_and_correlation --as-of 2026-11-19
```

The download writes one CSV per fund under `data/`, ending at the November 19, 2026 close. XLK starts December 22, 1998, VTI starts June 15, 2001, and GLD starts November 18, 2004. Prices use Yahoo's split-adjusted `Close`. Cash dividends and capital-gain distributions are included once on the ex-date. [Yahoo ETF history](https://finance.yahoo.com/quote/VTI/history/)

For historical replays, the cash proxy uses the previous federal business day's DFF fixing, carried forward on holidays. For a decimal quote `q` and `d` calendar days to the next close, the CSV rate is `365/d * log1p(q*d/360)`. The final rate is blank because that row ends the last interval. The November 2026 pricing contract uses the stipulated 3.71% rate. [FRED DFF](https://fred.stlouisfed.org/series/DFF) · [New York Fed publication schedule](https://www.newyorkfed.org/markets/reference-rates/effr)

`data/trailing_volatility_and_correlation.py` aligns the three funds on shared sessions. For the selected close, it reports annualized volatility and correlations of daily total returns over trailing five- and ten-year windows. Use a historical contract's start date to compare both estimates using only information through that close. Both windows are available from November 2014 onward on trading days with ten full years of history.

## Add a strategy

In `src/hedg_strategies.py`, write a function taking `(state, position)` and returning the desired holding in reference units. Negative holdings are short. For example, `return position` keeps the existing hedge without a fee. The state contains the date, levels observed through the current close, sessions remaining, and contract terms. Register the hedge in `STRATEGIES` in `benchmark/backtest_hedges.py` to include it in the CLI and default comparison, or call `backtest(bars, contract, strategy)` directly on one complete path.

When calling `backtest` directly, the default holder waits until expiry. To test early exercise, pass a function such as `exercise=lambda state: state.levels[-1] <= 80`. The engine checks the knock-out first, closes the hedge on termination, and discounts the final cash to the start date. Change premiums, barriers, strike, fees, cash rate, horizon, risk aversion, and example hedge size in `src/constants.py`.

## Reproduce the Results exhibits

From the repository root, activate the project environment and install the benchmark and plotting requirements. The three local daily price histories must cover the November 19, 2026 close. After installing the requirements, run the benchmark and pass the directory printed on its final line to the renderer.

```sh
python -m pip install -r benchmark/requirements.txt -r report/figures/requirements.txt
python -m benchmark.report_results
python -m report.generate_results --run runs/<timestamp>_report-results
cd report
latexmk -pdf report.tex
```

The benchmark writes raw per-strategy ETF paths and historical windows in timestamped child runs. The report run's `snapshot/run.json` identifies those children, the matched historical book run, input hashes, configurations, calibrations, and random streams. Its `book_path_wealth.csv` records VTI, GLD, and XLK discounted final wealth on each joint evaluation path for each copula model and book. Re-render a specific run after editing figure or table styles by repeating the second module command.

| Numerical CSV in the report run | Report output |
|---|---|
| `standalone_forward.csv` | Forward simulation of cumulative trading fees, discounted final wealth, and required premiums |
| `paired_premiums.csv` | Differences in required premium on paired simulation paths |
| `standalone_historical.csv` | Historical backtest of cumulative trading fees, premium-excluded P&L, and required premiums |
| `settlement_outcomes.csv` | Premium-excluded P&L and frequency by settlement type |
| `book_prices.csv`, `book_selection_differences.csv` | Required book premiums and paired differences in required book premium |
| `annual_book_choices.csv` | Hedge strategies by book leg and opening year |

The renderer writes native LaTeX tables under `report/tables/` and vector PDFs under `report/figures/`. The Results exhibits use a 5.5-inch print width, 10-point serif type, and grayscale markers. Table titles appear above the horizontal rules and figure captions below the plots. See the [NeurIPS 2026 author kit](https://neurips.cc/Conferences/2026/CallForPapers). Differences in required premium in the CSVs are dollars. The paired figure converts them to cents. Historical windows are matched on opening date, including when the three legs settle on different dates. The book selection criterion pools marginal estimates across copulas during training. The report evaluates each frozen book directly on discounted final book wealth using fresh evaluation paths for each copula model.
