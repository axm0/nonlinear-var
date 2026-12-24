# nonlinear-var

[![ci](https://github.com/axm0/nonlinear-var/actions/workflows/ci.yml/badge.svg)](https://github.com/axm0/nonlinear-var/actions/workflows/ci.yml)

Value at risk for a book of American options, knock-out puts, and variance swaps. A neural
network finds the scenarios that matter, and an exact solver reprices only those.

Repricing 50 options under 500 scenarios takes 25,000 PDE solves. Risk desks usually avoid that
cost with a Greeks expansion, which breaks down in the large moves VaR is meant to measure. This
project keeps the full-revaluation answer and removes most of the work.

| 100 dates, 2017 to 2026, 500 scenarios each | Time per date | Mean VaR error | Worst VaR error |
|---|---:|---:|---:|
| Full PDE revaluation | 3,335 ms | reference | reference |
| Delta-gamma-vega-theta | 129 ms | 8.2% | 37.4% |
| Neural surrogate alone | 22 ms | 0.21% | 1.07% |
| **Surrogate screen, then PDE on the worst 25** | **275 ms** | **0, on all 100 dates** | **0** |

Timings are from an Apple M4 Max using all CPU cores for every method.

![VaR error on each validation date](docs/var_error.png)

## Backtest

The surrogate priced 123 million options in 29 seconds, which makes a daily backtest practical:
2,450 trading days from March 2017 to December 2026, each with its own 500 scenarios.

| 99% one-day VaR | Exceptions | Rate | Kupiec p | Christoffersen p | Mean VaR |
|---|---:|---:|---:|---:|---:|
| Volatility-filtered scenarios | 21 | 0.86% | 0.47 | 0.17 | $65,000 |
| Plain historical scenarios | 38 | 1.55% | 0.011 | 0.00002 | $79,000 |

Plain historical simulation fails both tests: too many exceptions, and they cluster. Rescaling
past shocks to current volatility fixes both with a smaller average VaR.

It does not fix the size of the misses. On the 21 exception days the loss averaged 1.6 times the
97.5% expected shortfall, so the far tail is still too thin.

![One-day VaR against next-day P&L](docs/backtest.png)

## How it works

1. **Surface.** Each name has an SSVI implied-volatility surface that satisfies the
   Gatheral-Jacquier no-arbitrage conditions. Its level comes from Cboe's 30-day volatility index
   for that name. The model's variance-swap strike is matched to the index, because the index
   measures that and not at-the-money volatility.
2. **Full pricer.** Dupire's formula turns the surface into local volatility, and a
   Crank-Nicolson solver prices the option. Ikonen-Toivanen splitting handles early exercise.
   SSVI local variance diverges as time goes to zero, so each step uses the exact increment of
   total variance instead of its derivative. That cut the average repricing error on European
   options from 1.2 to 0.06 basis points of spot on the stock surface.
3. **Surrogate.** Because the solver reproduces the surface, the European part of an American
   option is already known in closed form. The network learns only the early-exercise premium. For
   knock-outs it learns the gap to the Reiner-Rubinstein formula. Mean error on 16,384 unseen
   contracts is 0.07 to 0.24 basis points of spot.
4. **Screen.** The surrogate ranks all 500 scenarios and the PDE reprices the worst 25. Each run
   also reports a margin: the distance from the tail to the best excluded scenario, divided by
   the largest surrogate error seen on the repriced set. The smallest margin over the 100 dates
   was 7.3. It is a diagnostic, not a proof, because errors on excluded scenarios are not
   observed.
5. **Scenarios.** Joint one-day shocks to spot and volatility for AAPL, AMZN, GOOG, GS, IBM, and
   SPX, rescaled by the ratio of today's EWMA volatility to the volatility on the day of the
   shock. Only past data is used.

## Are PDE derivatives worth buying?

Differential machine learning trains on slopes as well as prices. Slopes in six inputs cost 12
extra solves per point, so the fair comparison gives both methods the same number of solves.

| PDE solves | Prices and slopes, mean / p99 | Prices only, mean / p99 |
|---:|---:|---:|
| 13,312 | 0.29 / 3.2 bp | 0.31 / 2.7 bp |
| 53,248 | 0.19 / 2.0 bp | 0.31 / 2.6 bp |

At the larger budget slopes won. At the smaller one the result was mixed. This is one seed and
8,000 training steps for each run. The production networks use 262,144 prices without slopes.

## Limits

- Option prices are model prices. There are no historical option quotes here, so the backtest
  measures VaR against the model's own next-day value, not against traded prices.
- Skew is fixed for each surface, dividend yields are flat, and the T-bill rate stays constant
  across scenarios. Skew risk is therefore missing from the VaR.
- The book is hypothetical and is re-struck daily at constant moneyness and tenor.
- Knock-out monitoring is continuous in the pricer. In the one-day P&L the barrier is checked
  only at the close.
- One week of Cboe's AMZN index in March 2017 printed 5% to 10% and is treated as a data error.

## Run it

Prices for the five stocks come from daily TradingView CSV exports placed in
`data/tradingview/`. Those files are not included. Cboe data downloads automatically.

```sh
uv sync
uv run pytest                       # needs no market data
uv run python -m nlvar fetch
uv run python -m nlvar label        # PDE training prices, about 2 minutes
for k in american_put american_call knock_out_put; do uv run python -m nlvar train $k; done
uv run python -m nlvar validate     # surrogate, screen, and Greeks against full PDE
uv run python -m nlvar backtest
uv run python -m nlvar study
uv run python -m nlvar figures
```

Results are saved in `results/`. The tests check the solver against published American option
values, put-call symmetry, Reiner-Rubinstein barriers, and the implied surface itself, and check
that no scenario uses future data.

## References

Gatheral and Jacquier (2014), *Arbitrage-free SVI volatility surfaces* · Dupire (1994), *Pricing
with a smile* · Ikonen and Toivanen (2004), *Operator splitting methods for American option
pricing* · Huge and Savine (2020), *Differential machine learning* · Barone-Adesi, Giannopoulos,
and Vosper (1999), *VaR without correlations for portfolios of derivative securities* · Kupiec
(1995) · Christoffersen (1998)
