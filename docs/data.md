# Data

Everything needed to check the results is here except the raw vendor prices, which TradingView's
terms do not allow me to republish. The trained networks, daily VaR and P&L, and per-date
validation results are included, so the pricing accuracy tests run without any market data.

## Sources

| Input | Source | How it is obtained | Used for |
|---|---|---|---|
| AAPL, AMZN, GOOG, GS, IBM daily closes | TradingView | Manual CSV export, not included | Stock returns |
| VXAPL, VXAZN, VXGOG, VXGS, VXIBM | Cboe | Downloaded by `nlvar fetch` | 30-day implied volatility per stock |
| VIX and SPX | Cboe | Downloaded by `nlvar fetch` | Index variance swaps |
| IRX, 13-week T-bill index | Cboe | Downloaded by `nlvar fetch` | Discount rate |

Cboe files come from
`https://cdn.cboe.com/api/global/us_indices/daily_prices/{SYMBOL}_History.csv`.

The joined panel has 3,202 trading days, from 2014-03-27 to 2026-12-23. The start is set by GOOG,
which began trading in its current share class that day. One year is used to estimate the long-run
volatility level and 500 days fill the first scenario window, so VaR starts on 2017-03-21.

## Exporting the stock prices

1. Open the symbol on a TradingView daily chart.
2. Choose Go to, Custom range, and start from 2011-01-03 so that the history loads.
3. Open the layout menu, choose Download chart data, and keep UNIX timestamps.
4. Put the five files in `data/tradingview/`. File names like `BATS_AAPL, 1D.csv` are expected.

Closes are adjusted for splits and dividends. Checksums of the files used here:

```
434db2dc7d9f9ece6030f6cecf0d26741e1a4eac7a74bf80302cb28c0f8a2b49  BATS_AAPL, 1D.csv
46b950119d42b049c177c92c4892593ee682cbf1afc12f1a7d3806ffda02a94b  BATS_AMZN, 1D.csv
4be7dda1e23a066a58f9d7671544babacdea6af439d8621c362622f67c9ed436  BATS_GOOG, 1D.csv
343a48d8329465b0bb51adf2035eb8479a6ff284619ab2657d2dbbb1c831dcb1  BATS_GS, 1D.csv
66d3162ab10baab88fccbd3740fdced494b054794c9f1961bf47b23a6061b986  BATS_IBM, 1D.csv
```

Any other source of adjusted closes works if the files have `time` and `close` columns.

## Cleaning

- Inputs are joined on dates present in every price and volatility file. Rates carry the last
  value forward.
- A stock volatility print below 55% of its trailing 60-day median is treated as an error, and the
  previous value is carried forward. This catches Cboe's AMZN index in March 2017, which printed
  5% to 10% for a week while the stock was quiet. Upward spikes are never removed.

## Synthetic example data

`examples/synthetic_panel.csv` is a made-up market, so that anyone can run the pipeline. It has
1,100 days for five stocks and an index: a close, a 30-day implied volatility, and a short rate.
It comes from a random number generator with a fixed seed, in `src/nlvar/synthetic.py`. Its
parameters are round numbers chosen by hand and were not fitted to any market data. The names are
STOCK_1 to STOCK_5 and INDEX, and the dates start in the year 2101, so no row can be taken for a
real one. It has the same MIT licence as the code.

`uv run python -m nlvar demo` labels a small training set, trains three small networks, and runs
the validation, backtest, risk report, and figures on this market. It took one minute with six
cores of an M4 Max. Everything goes to `synthetic_output/`, which is not in the repository, and
every report there is marked as synthetic. The numbers say nothing about real markets, and the
small networks are much less accurate than the included ones.

`uv run python -m nlvar.synthetic` writes the file again.

**Why not real data.** TradingView's terms do not allow its data to be passed on. Cboe's website
terms allow one copy for personal, non-commercial use and forbid distribution without written
consent, and its disclaimers say the same about index values. So neither is included.

## Included results

| File | Contents |
|---|---|
| `models/*.pt` | The three trained networks |
| `results/fit_*.json` | Pricing error on unseen contracts |
| `results/validate_dates.csv` | VaR and expected shortfall by method on 100 dates, for the book and the stock options alone |
| `results/validate.json` | Summary of those errors, and timings |
| `results/backtest_daily.csv` | Daily P&L, VaR, and expected shortfall |
| `results/backtest.json` | Exception counts and test p-values |
| `results/explain.json` | Greeks of the whole book, stress grid, VaR by name, and the largest VaR moves |
| `results/screen_study.json` | The screen on wrong surrogates: every setting, family, and case |
| `results/screen_timing.json` | The fixed and the settled screen timed side by side |
| `results/fresh_seeds.json` | The random-error part of that study with six new seeds |
| `results/wrong_networks.json` | Price errors of the wrong knock-out networks in that study, and the share of inputs outside the training range |
| `results/baselines.json` | Rankers that need no network against the included ones, and the backtest with two of them |
| `results/baselines_runs.csv` | The same by date, book, method, and shock size |
| `results/checks.json` | Solver error, the old time step, and how large losses beyond VaR should be |
| `results/study.json` | Slopes against prices at equal PDE cost |
