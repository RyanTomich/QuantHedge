# Decisions

Follow the setup commands in [README.md](README.md). `data/download_market_history.py` produces the daily input files, `data/trailing_volatility_and_correlation.py` reports trailing volatility and correlations, `benchmark/backtest_hedges.py` reports historical hedge results, and `benchmark/simulate_hedges.py` reports single-fund Monte Carlo results.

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
