# Decisions

Follow the setup commands in [README.md](README.md). `data/download_market_history.py` produces the daily input files, `data/trailing_volatility_and_correlation.py` reports trailing volatility and correlations, `benchmark/backtest_hedges.py` reports historical hedge results, and `benchmark/simulate_hedges.py` reports single-fund Monte Carlo results.

## December 7, 2026 — Five Results exhibits from one production benchmark

Run `python -m benchmark.report_results` from the repository root and pass its printed directory to `python -m report.generate_results --run <directory>`. The README's exhibit map names the full-precision CSV behind each table and figure. Child runs retain path IDs, matched opening dates, settlement outcomes, policy settings and data fingerprints. The appendix reports the leg choices made at each annual reselection.

Cash Only and a static short of 0.25 units provide simple benchmarks for the five family representatives. DP is the active comparator. The direct Blend–Weekly contrast uses within-path score differences just like the five DP comparisons. Historical tail means use the lowest 49 premium-excluded outcomes in 975 overlapping windows. In the settlement figure the lowest-premium forward family representative is held fixed in replay. An unobserved settlement category has a count of zero and undefined conditional P&L.

For forward book pricing, retain the existing training criterion and candidate menus. On the held-out paths, score the sum of the three leg wealths separately under each copula. The earlier December 6 selection table pools the standalone estimates across the two evaluation scenarios. Direct scoring allows the committee to recover each displayed scenario premium from one sample of joint outcomes. All nine books share paths within each scenario. Fixed Delta Band uses the standard 0.05 half-width on all legs in the homogeneous book, including VTI, whose configured band uses 0.04.

The [published dataset](runs/2026-12-07T181340.081089Z_report-results/snapshot/run.json) reconciles all scenario prices to direct path sums and pairwise covariances. Joint and independent selection required $9.470 and $9.482, respectively, under Student-t dependence. Their paired difference was −1.22 cents (95% Monte Carlo interval −3.34 to +0.90 cents). The $3.200 book cushion is much larger than this estimated selection gain. The all-Rollout and joint forward books matched on every path. An independent rerun of the [XLK forward benchmark](runs/simulation/2026-12-07T182243.108072Z_xlk-monte-carlo) reproduced its paths, summaries and paired comparisons byte for byte.

## December 6, 2026 — Terminal rollout, holding-period settlement and joint hedge selection

Run the twelve default policies with `python -m benchmark.simulate_hedges VTI data/vti.csv --paths 32768 --seed 731021`. Use seeds 731022 for GLD and 731023 for XLK. For historical validation run `python -m benchmark.backtest_hedges VTI data/vti.csv --first-year 2022` for each fund. The holder, GARCH law, transaction cost and risk aversion are common to all strategies. These production forward prices use the empirical mean and population variance of discounted final wealth.

| ETF | Paid | Cash P* | DP P* | Terminal rollout P* | 50/50 blend P* | One-day settlement P* | Selected horizon and P* |
|---|---:|---:|---:|---:|---:|---:|---|
| VTI | $3.20 | $3.502 | $2.024 | $2.021 | $2.038 | $2.788 | 10 sessions, $2.189 |
| GLD | $3.04 | $3.359 | $2.202 | $2.199 | $2.208 | $3.177 | 21 sessions, $2.273 |
| XLK | $6.43 | $10.142 | $4.772 | $4.771 | $4.750 | $6.913 | 10 sessions, $4.960 |

Use the executable baseline policy's continuation moments to score each of nine terminal-hedge actions. The earlier wealth-grid solver could predict negative squared error and incur over $18 of fees. It remains available as `terminal_mean_variance` for reproductions. Rollout cost $0.293, $0.266 and $0.516 on average in the new run. Each paired 95% interval for its change in required premium versus DP includes zero. The XLK blend lowered the premium by 2.19 cents (paired interval for the reduction 1.25–3.14 cents). Extending the settlement rule's horizon improved every forward quote relative to its one-day version. DP still had the lower required premium on all three funds. [VTI](runs/simulation/2026-12-06T212438.850711Z_vti-monte-carlo/strategy_comparison.csv) · [GLD](runs/simulation/2026-12-06T212438.855685Z_gld-monte-carlo/strategy_comparison.csv) · [XLK](runs/simulation/2026-12-06T212438.863719Z_xlk-monte-carlo/strategy_comparison.csv)

Historical validation covers 975 overlapping openings per ETF, January 3, 2022 through November 19, 2025. Each cohort uses the five prior years through the previous year-end to fit its market, one year for yield and 4,096 synthetic paths to choose the settlement period. Rollout's historical required premiums exceeded DP by $0.063, $0.068 and $0.075. The XLK blend required $4.208 versus $4.246 for DP. The longer settlement hedge required $2.755, $0.370 and $4.629 versus $2.191, $0.000 and $6.476 for its one-day version. Historical windows may contain directional risk premia. [VTI](runs/2026-12-06T212123.616455Z_vti-production-hedge-replay/strategy_comparison.csv) · [GLD](runs/2026-12-06T212123.618612Z_gld-production-hedge-replay/strategy_comparison.csv) · [XLK](runs/2026-12-06T212123.616226Z_xlk-production-hedge-replay/strategy_comparison.csv)

Run `python -m benchmark.robust_book --config benchmark/example_book.json --select-hedges --paths 16384 --seed 527618`. Each leg chooses from the named menu documented in the README. Distinct random streams train the horizons and the book and evaluate the frozen choices. The independently selected book held rollout for VTI and GLD and the blend for XLK. The joint book held rollout on all three. Under the binding Student-t scenario the required premiums were $10.817 configured, $9.463 independent and $9.449 joint, against $12.67 paid. The incremental reduction from joint selection was 1.50 cents (paired 95% interval for the reduction −0.19 to 3.18 cents). The named menu differs from the temporary study's wider search over weights. [Forward book and premium decomposition](runs/simulation/2026-12-06T212433.466245Z_robust-book/book_summary.csv)

For the walk-forward book, run `python -m benchmark.combined_book --config benchmark/example_book.json --select-hedges --first-year 2022`. Across the 975 matched windows the configured book required $6.940, independent selection $7.383 and joint selection $7.188. Relative to independent selection, joint selection raised mean discounted wealth from $5.948 to $6.056 and lowered its standard deviation from $2.570 to $2.395. The configured book did better historically. All three strategies use the same exercise rule. These overlapping historical outcomes carry no independent-window confidence interval. [Historical book comparison](runs/2026-12-06T212114.791198Z_named-hedge-selection-historical-replay/book_summary.csv)

Verification used `python -m unittest discover -s test`, direct comparison with the temporary strategy prototype and replay of the three archived 1,000-path seed-42 runs. The 33,387 live holdings checked for the three new policies agreed with the prototype to within 6e-14 units. All ten original policies reproduced their archived settlement dates and exit reasons. The largest absolute difference across 30,000 original path/strategy outcomes was below $3e-12 for P&L and fees.

## December 6, 2026 — Geometric GARCH replacement

Fit one GARCH-in-Mean / GJR-GARCH(1,1)-t model per ETF using five years of log total returns. Historical decisions filter each close using the real-world mean. The forward score normalizes geometric total growth to the stipulated cash rate in every variance state. All ten hedges and both forward copulas consume the same discrete shock distribution. Existing dated runs preserve the earlier research.

An unconstrained variance-in-mean coefficient of 7.21 for the VTI cohort calibrated in December 2019 made the filter overflow during the March–April 2020 selloff. Constraining this coefficient to ±5 (decimal return units) during joint estimation allowed every historical cohort to filter through its final contract. The bound was selected after examining that historical failure. It bound in 6 of 19 VTI, 4 of 16 GLD and 5 of 22 XLK fits. Use `python -m benchmark.validate_market` to reproduce the following checks from the trade-date data.

| ETF | Mean daily QLIKE | Returns below forecast 1% quantile | Weekly hedge worst-5% historical P&L | Archived weekly hedge on same dates | Inception put / refined grid |
|---|---:|---:|---:|---:|---:|
| VTI | −8.24265 | 1.55% | −$1.841 | −$1.111 | $1.4512 / $1.4533 |
| GLD | −7.97840 | 1.47% | $1.008 | $1.028 | $1.5932 / $1.5974 |
| XLK | −7.30867 | 1.88% | −$0.668 | −$0.548 | $3.7970 / $3.8014 |

The forecast sample contains 1,226 sessions per ETF from January 2022 through November 19, 2026. Weekly hedge results cover 975 complete, overlapping 251-session contracts per ETF opened January 3, 2022 through November 19, 2025. Archived columns come from the December 6 ten-hedge historical replays, filtered to those same openings. On the 1,003 forecast dates in 2022–2025 with archived calibration inputs, the new and archived variance forecasts scored −8.191 / −7.835 for VTI, −8.269 / −8.178 for GLD and −7.392 / −7.178 for XLK, using the same squared GARCH-M surprises as variance proxies. Lower QLIKE is better. Variance forecast scores improved on this sample while the weekly hedge's historical tail P&L declined for all three ETFs.

The standard pricing grid uses 32 shocks, 81 variance nodes plus the inception variance, and 0.25-point price spacing. Doubling both shock and variance resolutions changed inception values by less than half a cent on all three funds. With 2,000 common random paths and seed 42, mean discounted P&L in the worst 5% of paths for the weekly hedge at 6 / 8 / 10 standard-deviation cutoffs was −$3.486 / −$3.483 / −$3.768 for VTI, −$4.142 / −$4.220 / −$4.384 for GLD and −$3.800 / −$3.912 / −$4.085 for XLK. Historical tail breaches and this cutoff sensitivity both matter when interpreting the required premium.

## December 6, 2026 — Comparison of all ten hedges

Ran the default ten strategies with `python -m benchmark.simulate_hedges VTI data/vti.csv --paths 10000 --seed 42` and `python -m benchmark.backtest_hedges VTI data/vti.csv`, repeating for GLD and XLK. The eight prior strategies reproduced their December 4 outcomes path by path and window by window. The historical replays used 4,752 VTI, 3,996 GLD and 5,507 XLK overlapping windows.

Terminal mean–variance changed the simulated required premium relative to the existing DP by −$0.0066 for VTI, +$0.0051 for GLD and −$0.0045 for XLK. Each paired 95% Monte Carlo interval included zero. It paid higher average fees and improved the mean P&L of the worst 5% of simulated paths on every fund. Its historical required premiums exceeded the existing DP by $0.101, $0.125 and $0.241, respectively.

The settlement-cost hedge held cash on every path and window. Replaying the same observations with `include_settlement=False` produced identical outcomes. The immediate fee alone kept the one-session rule from opening a hedge. Cash ranked joint first historically and joint last in each no-risk-premium simulation.

Using `benchmark/example_book.json`, the Gaussian and four-degree Student-t models required $8.2019 and $8.1973 for the book. The paired 95% Monte Carlo interval for Student-t minus Gaussian was [−$0.0911, +$0.0819]. The larger estimate left a $4.4681 cushion on $12.67 received. On 3,996 matched historical windows, the configured book required $8.6465 versus $1.3701 for the all-cash book. [All hedge results and comparisons](runs/2026-12-06T201054Z_hedge-comparison/strategy_comparison.csv) · [Book uncertainty](runs/2026-12-06T201054Z_hedge-comparison/book_paired_differences.csv)

## December 6, 2026 — Terminal risk, settlement costs, and joint selloffs

Added `terminal_mean_variance` and `settlement_cost_hedge` to the default single-fund runs. The first uses nine holdings and a precommitted terminal objective. The second uses a one-close liquidation penalty, with a zero-penalty control in its constructor. The separate `python -m benchmark.robust_book --config benchmark/example_book.json` study holds the hedges and marginal laws fixed and compares Gaussian dependence with a four-degree Student-t stress. Check the tree solution, settlement moments and book premium reconciliation with `python -m unittest test.test_new_hedges test.test_robust_book`. These checks use synthetic fixtures.

## December 4, 2026 — Full-horizon dynamic programming hedge

Compared all eight strategies using the historical replay and forward simulation commands below for VTI, GLD and XLK. The DP chooses among nine holdings using discounted trading fees and one-session risk penalties. Both benchmarks score the resulting terminal P&L with the same mean–variance objective.

Across 10,000 simulated paths per fund with seed 42, DP had the lowest L. It improved on the weekly minimum-variance hedge by $0.054 per VTI contract, $0.067 for GLD and $0.009 for XLK. The paired 95% Monte Carlo interval for the XLK improvement included zero. DP paid lower average fees and had a worse mean P&L in the worst 5% of paths than weekly on all three funds. Historically, DP ranked third on VTI, second on GLD and third on XLK. Cash ranked first on each fund.

## December 4, 2026 — Seven-strategy forward simulation

Used geometric Brownian motion with five-year trailing volatility and a constant distribution yield. Setting expected total return to the cash rate implements the contract's no-risk-premium assumption. Actual calendar gaps determine price variance, expected growth, distributions, and cash interest. Kept the existing equal-session put model for the holder and hedge policies so each strategy faces the same exercise decisions in both benchmarks.

Ran `python -m benchmark.simulate_hedges VTI data/vti.csv --paths 10000 --seed 42`. In `strategy_comparison.csv`, the weekly minimum-variance band had the lowest L (−$1.628) with mean fees of $0.357 and a required premium of $1.572. The daily minimum-variance band cost $0.441 on average and reduced the average loss in the worst 5% of paths from $0.468 to $0.162. These estimates describe the constant-volatility model.

## November 29, 2026 — Smaller fixed short and weekly minimum-variance reviews

Ran `python -m benchmark.backtest_hedges VTI data/vti.csv` and repeated for GLD and XLK with all seven policies. Used the same 0.125-unit short and five-session review schedule on every fund. The weekly hedge kept the daily minimum-variance target and 0.05-unit half-width so the comparison isolated review frequency.

Weekly reviews lowered historical L versus daily reviews by $0.231 on VTI, $0.071 on GLD and $0.315 on XLK. The 0.125-unit short halved fees versus 0.25 units on all three funds and improved L, with larger losses in the worst 5% of windows. Cash had the lowest historical L for every fund. Among active hedges, the smaller short had the lowest L for VTI and XLK, and weekly reviews had the lowest L for GLD.

## November 27, 2026 — Four hedge policies on matched historical windows

Run `python3 -m benchmark.backtest_hedges VTI data/vti.csv --strategies unhedged delta_band minimum_variance_band adaptive_delta_band` and repeat with GLD and XLK. Kept 0.05 reference units as an untuned half-width. The fixed-band policies change the hedge target, and the adaptive policy changes the width around delta. The same year-end estimates and holder rule apply to all four. The default-width replay covered 4,752 VTI, 3,996 GLD, and 5,507 XLK windows. Cash only had the lowest historical required premium for each fund. Among the active hedges, the one-day minimum-variance target had the lowest historical required premium for all three. Pricing under the project's no-risk-premium assumption requires a separate evaluation.

## November 27, 2026 — Data history and estimation windows

Kept each fund's full available Yahoo history through the project cutoff. Truncating all files to GLD's listing would discard 860 VTI sessions and 1,485 XLK sessions. The download produced 6,396 VTI rows, 5,536 GLD rows and 7,021 XLK rows. All three November 19 closes matched the brief.

Kept five years as the baseline lookback and ten years for sensitivity. Running `python -m data.trailing_volatility_and_correlation --as-of 2026-11-19` gave five-year annualized volatilities of 17.70% for VTI, 19.28% for GLD and 26.60% for XLK. The ten-year values were 18.40%, 16.61% and 25.38%. This comparison measures sensitivity to the estimation period. Hedge performance under the two estimates has yet to be tested.
