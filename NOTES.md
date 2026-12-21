# Time-Series Momentum Across Asset Classes with Volatility Scaling

## What it is
A Moskowitz-Ooi-Pedersen style time-series momentum (TSMOM) backtest on 10 liquid ETFs: SPY, EFA, EEM (equity), TLT, IEF, HYG (bonds), GLD, DBC, USO (commodities), UUP (dollar). Each asset goes long if its trailing 12-month (252-day) return is positive and short if negative. Each position is sized to a 10% annualized vol target using 60-day realized vol, capped at 3x leverage per asset. The book is rebalanced monthly and combined equal-risk (1/N of each vol-targeted position). Signals use data through the month-end close and trade from the next day. Costs are 2 bps one-way on turnover. Benchmarks: equal-weight (monthly rebalanced), 60/40 SPY/TLT, and a long-only version (flat instead of short).

Data: yfinance adjusted closes, downloaded from 2006-01-01, backtest evaluated from 2008-01-01 to 2026-09-25. Late-starting ETFs join once they have 252 days of history: HYG (2007-04-11), UUP (2007-03-01), USO (2006-04-10), DBC (2006-02-06); the rest start 2006-01-03. Raw prices are in `prices.csv`.

## Scope / role
Solo project: data pipeline, signal and sizing logic, cost model, benchmarks, diagnostics, charts, and write-up. Single script `tsmom.py`; all numbers in `results.txt` come from that run. Simplifications: costs charged on target-weight changes only (no intra-month drift trading), no financing/borrow cost on leverage or shorts, ETFs rather than futures, survivorship/selection of the universe is by me (ETFs that exist today).

## Results (all from the run, 2008-01 to 2026-09, net of 2 bps costs)
| Strategy | Ann. return | Vol | Sharpe | Max DD | Monthly skew |
|---|---|---|---|---|---|
| TSMOM 12m (net) | 2.5% | 5.2% | 0.48 | -11.9% | -0.15 |
| Long-only 12m | 3.3% | 4.3% | 0.76 | -9.0% | -0.34 |
| Equal-weight | 5.4% | 10.7% | 0.50 | -33.5% | -1.05 |
| 60/40 SPY/TLT | 8.9% | 11.6% | 0.77 | -29.1% | -0.61 |

Honest read: on this sample, TSMOM did NOT beat 60/40 or the long-only version on Sharpe. Its value is diversification and drawdown control, not raw return. Its low return is partly structural: 1/N of 10%-vol positions gives only ~5% portfolio vol (average gross exposure 0.92x). Scaling to 10% ex-post vol would take ~1.9x leverage for ~4.8% return (illustrative, ignoring financing).

Sub-period Sharpe (TSMOM net / 60-40): 2008-2012 0.20 / 0.53; 2013-2019 0.50 / 1.41; 2020-2021 0.12 / 1.26; 2022 1.11 / -1.42 (TSMOM +6.4%, 60/40 -24.5%); 2023-latest 0.95 / 1.10.

Diagnostics:
- Monthly correlation to SPY: -0.05. Regression vs SPY (monthly, Newey-West 6 lags): alpha 2.69%/yr (t=2.41), beta -0.02 (t=-0.47), R2 0.00. The alpha is significant-looking but is on a low-vol book and is close to the ordinary return level, i.e. it is mostly just the strategy's own return, uncorrelated to equities.
- 5 worst SPY months (2008-10, 2020-03, 2009-02, 2008-09, 2022-09): TSMOM averaged +1.8% (range -0.0% to +3.0%) versus 60/40 losing 3.7% to 10.1% each.
- Worst TSMOM month: -3.9% (2010-05). No momentum-crash-style month appears in this sample.
- Turnover: about 3.5x per year one-way; cost drag only 0.07%/yr (net 2.5% vs gross 2.6%). Costs are small here because ETF trading is cheap and rebalancing is monthly.
- Contribution (gross, sum of daily contributions): equity 21.1%, commodity 16.1%, bond 13.5%, currency -2.0%; total 48.7%. Largest single: SPY 13.7%, HYG 8.4%; UUP was the only loser.
- Lookback sensitivity (net Sharpe): 1m 0.14, 3m 0.50, 6m 0.69, 12m 0.48, equal-blend of the four 0.58 (vol 4.3%, max DD -8.4%, skew +0.30). Returns are not tuned to the best lookback; 12m was pre-specified.

## Tech and methods
Python (pandas, numpy, statsmodels OLS with HAC/Newey-West errors, matplotlib), yfinance; volatility targeting, look-ahead-safe signal timing, transaction-cost modeling, benchmark construction, sub-period and tail-month analysis, factor-style alpha/beta regression, attribution by asset class.

## Status
Complete and reproducible: run `python3 tsmom.py` (uses cached `prices.csv`; delete it to re-download). Outputs: `results.txt`, `equity_curve.png`, `contribution.png`. Possible extensions: futures data with proper carry/roll, financing costs, portfolio-level vol targeting, cross-sectional momentum comparison.
