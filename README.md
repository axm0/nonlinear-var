# nonlinear-var

[![ci](https://github.com/axm0/nonlinear-var/actions/workflows/ci.yml/badge.svg)](https://github.com/axm0/nonlinear-var/actions/workflows/ci.yml)

Value at risk for a book of American options, knock-out puts, and variance swaps. A fast approximation
ranks the scenarios, and an exact solver reprices only the worst ones. Closed forms alone rank them well
enough to get VaR right on all 100 test dates. A small neural network on top adds an accurate VaR with no
solver calls.

Repricing 50 options under 500 scenarios takes 25,000 PDE solves. Each scenario changes volatility as
well as spot, so every option needs a new solve in it. One solve does give prices at many spots, but only
for one fixed volatility surface, and here the surface also moves with spot. A common shortcut
is a Greeks expansion, which breaks down in the large moves VaR is meant to measure. This
project keeps the full-revaluation answer and removes most of the work.

| 100 dates, 2017 to 2026, 500 scenarios each | PDE solves per date | Time per date | Mean VaR error | Worst VaR error |
|---|---:|---:|---:|---:|
| Full PDE revaluation | 25,150 | 3,214 ms | reference | reference |
| *One method alone* | | | | |
| Delta-gamma-vega-theta | 300 | 131 ms | 8.2% | 37.4% |
| Closed forms, no network | 0 | 7 ms | 8.2% | 23.1% |
| 5 by 3 spot-volatility grid per option, no network | 900 | 205 ms | 0.98% | 5.3% |
| The same solver on a 100 by 12 grid, not 400 by 100 | 25,150, coarser | 146 ms | 0.31% | 2.2% |
| The same solver on a 200 by 25 grid | 25,150, coarser | 495 ms | 0.11% | 0.62% |
| Closed forms plus network | 0 | 20 ms | 0.27% | 1.54% |
| *Ranking, then PDE on the worst 25* | | | | |
| Ranked by the closed forms, no network | 1,400 | 268 ms, 12.0x faster | 0, on all 100 dates | 0 |
| Ranked with the network | 1,400 | 279 ms, 11.6x faster | 0, on all 100 dates | 0 |

The speedup comes from repricing 25 scenarios instead of 500, not from the network. Ranking with the
closed forms alone is just as fast.

Index variance swaps have a closed form and carry much of the risk, which flatters every method.
On the stock options alone the Greeks expansion is off by 13.8% on average and 55.9% at worst, the
network by 0.45% and 1.39%, and both screened results are still exact on all 100 dates.

The book is made up, and every price is a model price. "Exact" means equal to full revaluation with the
same solver. The Greeks expansion has no spot-volatility cross term. Adding it changes little: 8.4%
instead of 8.2%.
Timings are from an Apple M4 Max using all CPU cores for every method. `nlvar time-methods` runs all of
them in turn on 20 of the dates, five times. The table has the median run. Other programs were running,
but no method's five runs differed by more than 5%.

![VaR error on each validation date](docs/var_error.png)

## What the network adds

One date's option prices depend on two numbers per scenario, spot and volatility, so simple methods are
strong rivals. I wrote down the comparison first and then ran it on the same dates, scenarios, and
budget of 25. The result for the closed forms was already known from the study further down. The
Greeks and the grids were new on these dates. Each ranker has 200 runs, 100 dates for the whole book and for the stock options.

| Ranker, then PDE on the worst 25 | PDE solves per date | Wrong VaR | Wrong shortfall | Margin below 1 |
|---|---:|---:|---:|---:|
| Closed forms plus network | 1,400 | 0 | 0 | 0 |
| Closed forms alone | 1,400 | 0 | 1 | 108 |
| Greeks | 1,650 | 0 | 4 | 150 |
| Greeks with the cross term | 1,850 | 1 | 6 | 153 |
| 5 by 3 grid | 2,150 | 0 | 0 | 0 |
| 5 by 5 grid | 2,650 | 0 | 0 | 0 |

- **The screen does not need the network.** The closed forms got every VaR right at the same cost, and
  the grids got everything right with 54% to 89% more solves and no training.
- **The network gives a wider margin.** The margin, explained below, is the warning that a screened
  result may be wrong. With the closed forms it is below 1 in 108 of 200 runs although every VaR is right.
- **Without repricing, the network was the most accurate of these rankers, but not of everything I
  tried.** Its mean error is 0.27%, against 0.48% for the 5 by 5 grid, which needs 1,400 solves per date.
  I did not tune the grid. The solver itself on a coarser grid, 200 by 25 steps, is off by only 0.11%
  and needs no training. It takes 25 times as long as the network. I added that comparison later. The
  network's training prices took 786,432 solves, as many as the 5 by 3 grid needs for 874 dates.

[docs/baselines.md](docs/baselines.md) has the plan and all results, including larger shocks.

## Backtest

With the network, 123 million option prices took 27 seconds. The backtest uses it without repricing:
2,450 trading days from March 2017 to December 2026, each with its own 500 scenarios.

| 99% one-day VaR | Exceptions | Rate | Kupiec p | Christoffersen p | Mean VaR |
|---|---:|---:|---:|---:|---:|
| Volatility-filtered scenarios | 21 | 0.86% | 0.47 | 0.17 | $65,000 |
| Plain historical scenarios | 38 | 1.55% | 0.011 | 0.00002 | $79,000 |

Plain historical simulation fails both tests: too many exceptions, and they cluster. With
past shocks rescaled to current volatility, VaR passes both, and the average VaR is smaller. The
second test sees only consecutive days. The worst 250 days still had 7 exceptions, and four fell
between January and March 2020.

On the 21 exception days the loss averaged 1.6 times the 97.5% expected shortfall. A correct model
would give about 1.15 with normal losses and 1.35 to 1.44 with fat-tailed ones (Student t, 4 and 3
degrees), because exceptions are the worst 1% of days and not the worst 2.5%. So losses beyond VaR look larger than the
model expects, though 21 days is a small sample and the fattest of these tails would give
1.58 or more 17% of the time. `nlvar checks` runs this comparison.

The backtest passes without the network too. VaR from the closed forms alone has 20 exceptions, and VaR
from the 5 by 3 grid has 21, with p-values above 0.15 in both tests. The closed forms' VaR is 7.5% away
from the network's on an average day, and the backtest does not notice.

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
   contracts is 0.07 to 0.36 basis points of spot. It is largest close to the barrier,
   where the worst is 35 basis points.
4. **Screen.** The surrogate ranks all 500 scenarios and the PDE reprices the worst 25. Each run
   also reports a margin: the distance from the tail to the worst scenario left out, divided by the
   largest surrogate error seen on the repriced set. The smallest margin over the 100 dates was 5.4,
   or 3.8 for the stock options alone. It is a diagnostic, not a proof, because errors on the
   scenarios left out are not observed.
5. **Scenarios.** Joint one-day shocks to spot and volatility for AAPL, AMZN, GOOG, GS, IBM, and
   SPX, rescaled by the ratio of today's EWMA volatility to the volatility on the day of the
   shock. Only past data is used.
6. **Report.** `nlvar explain` gives the book's Greeks, a spot and volatility stress grid, VaR by
   name, and the reasons VaR moved between two dates. Changing the market, the scenario window, and the
   volatility scaling in a different order gives a different split, so the report averages over all
   six orders. The parts always add up.

The formulas, choices, and a sampling bug that hid from the first test set are in
[docs/method.md](docs/method.md).

## Why VaR moved

| Change in VaR | Before | After | Market | New scenarios | Volatility scaling |
|---|---:|---:|---:|---:|---:|
| 2025-04-08 to 04-09 | $62,817 | $168,733 | +$34,171 | +$8,412 | +$63,333 |
| 2026-07-13 to 07-14 | $83,730 | $172,049 | +$3,136 | +$7,033 | +$78,149 |
| 2020-04-03 to 04-06 | $340,498 | $427,833 | +$45,426 | $0 | +$41,910 |

## When the surrogate is wrong

The screen is exact only if the true worst scenarios are among the 25. I tested a rule that keeps
repricing while the margin is below 1, on networks and pricers made wrong on purpose. The plan and its
pass marks were written first, and settings were chosen on other dates.

| 100 dates, book and stock options | Runs | Fixed 25: wrong VaR | Rule: wrong VaR |
|---|---:|---:|---:|
| Included networks | 200 | 0 | 0 |
| Random error added to prices | 4,800 | 858 | 1 |
| Bias in one region of the inputs | 3,600 | 3 | 1 |
| Undertrained networks | 3,200 | 0 | 0 |
| Inputs outside the training range | 800 | 0 | 0 |
| One bad scenario hidden from the screen | 200 | 171 | 171 |

- With the included networks the rule costs nothing: the same 1,400 PDE solves per date.
- It missed one of its four pass marks. A fixed budget with the same cost had fewer errors without a
  warning, 0 against 2. So it is not the default, and it stays available as `var.settled_tail`.
- The margin already warned about 860 of the 861 wrong results in the middle four rows. If it is
  below 1, reprice everything. I worked out that advice after seeing these results, so it has not had
  its own test.
- The alarm is cautious. With the fixed 25 it rang in 3,611 of those 12,400 runs, and VaR was wrong in
  860 of them.
- On wrong networks the rule is not free. It repriced 94 scenarios on average, and 176 with random error.
- A repeat of the random-error runs with six new seeds gave the same verdict. The rule was wrong without
  a warning in 8 of 9,600 runs, by up to 33%, against 2 for a fixed budget with the same cost.
- Expected shortfall is less safe than VaR. It was wrong without a warning in 53 of the 12,400 runs
  with the rule and in 15 with the fixed 25.
- Nothing short of full revaluation is sure to find a single hidden scenario. Ten random checks found
  it in 3 of 171 cases.

Details are in [docs/fallback.md](docs/fallback.md).

## Data

The trained networks, daily VaR and P&L, and every validation result are in this repository.
Cboe volatility, index, and T-bill data download automatically. Stock prices are TradingView
exports, which I cannot republish. [docs/data.md](docs/data.md) has the source of every series,
export steps, checksums, and cleaning rules.

A small synthetic market in `examples/` lets anyone run the whole pipeline. It comes from a random
number generator and is not fitted to real prices. Its results are kept apart and mean nothing about
real markets.

## Are PDE derivatives worth buying?

Differential machine learning trains on slopes as well as prices. Slopes in six inputs cost 12
extra solves per point, so the fair comparison gives both methods the same number of solves.

| PDE solves | Prices and slopes, mean / p99 | Prices only, mean / p99 |
|---:|---:|---:|
| 13,312 | 0.29 / 3.2 bp | 0.31 / 2.7 bp |
| 53,248 | 0.19 / 2.0 bp | 0.31 / 2.6 bp |

At the larger budget slopes won. At the smaller one the result was mixed. This is one seed and
8,000 training steps for each run. Four times more prices did not improve the prices-only network, so
the number of steps, not of solves, was probably its limit. The production networks use 262,144 prices without slopes.

## Limits

- Option prices are model prices. There are no historical option quotes here, so the backtest
  measures VaR against the model's own next-day value, not against traded prices.
- The 100 validation dates are not independent. Neighbouring dates share about 95% of their scenarios,
  and only about five 500-day windows do not overlap. The stock-option runs use the same dates again.
- Skew is fixed for each surface, dividend yields are flat, and the T-bill rate stays constant
  across scenarios. Skew risk is therefore missing from the VaR.
- The book is hypothetical and is re-struck daily at constant moneyness and tenor.
- Knock-out monitoring is continuous in the pricer. In the one-day P&L the barrier is checked
  only at the close.
- One week of Cboe's AMZN index in March 2017 printed 5% to 10% and is treated as a data error.

## Run it

You need [uv](https://docs.astral.sh/uv/), which also gets Python 3.12 or 3.13 if it is missing. The
tests use the included networks and need no market data. Neither does the demo, which runs every step on
the synthetic market and writes to `synthetic_output/`. It takes about a minute on an Apple M4 and
several minutes on a slower machine.

```sh
git clone https://github.com/axm0/nonlinear-var.git
cd nonlinear-var
uv sync
uv run pytest
uv run python -m nlvar demo
uv run python -m nlvar time-methods --synthetic   # the timings, on the synthetic market
```

To rerun the real results, put the five price files in `data/tradingview/` as described in
[docs/data.md](docs/data.md).

```sh
uv run python -m nlvar fetch
uv run python -m nlvar validate     # surrogate, screen, and Greeks against full PDE
uv run python -m nlvar backtest
uv run python -m nlvar explain --date 2025-04-09
uv run python -m nlvar figures
uv run python -m nlvar baselines    # rankers that need no network, against the network
uv run python -m nlvar coarse-solver  # the same solver on coarser grids, about 6 minutes
uv run python -m nlvar time-methods   # the times in the first table, about 8 minutes
uv run python -m nlvar checks       # solver error and expected shortfall; needs no market data

# Optional: train the networks again
uv run python -m nlvar label
for k in american_put american_call knock_out_put; do uv run python -m nlvar train $k; done
uv run python -m nlvar study        # slopes against prices; needs the test set from `label`

# Optional: the study of wrong surrogates. It needs the training sets from `label`
uv run python -m nlvar screen
uv run python -m nlvar time-screen
uv run python -m nlvar fresh-seeds
uv run python -m nlvar wrong-networks
```

Results are saved in `results/`. The tests check the included networks against the PDE on new
contracts, and the solver against published American option values, put-call symmetry, Reiner-Rubinstein
barriers, and the implied surface itself, and check that no scenario uses future data.

## References

Gatheral and Jacquier (2014), *Arbitrage-free SVI volatility surfaces* · Dupire (1994), *Pricing
with a smile* · Ikonen and Toivanen (2004), *Operator splitting methods for American option
pricing* · Huge and Savine (2020), *Differential machine learning* · Barone-Adesi, Giannopoulos,
and Vosper (1999), *VaR without correlations for portfolios of derivative securities* · Kupiec
(1995) · Christoffersen (1998)
