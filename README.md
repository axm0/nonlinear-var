# nonlinear-var

[![ci](https://github.com/axm0/nonlinear-var/actions/workflows/ci.yml/badge.svg)](https://github.com/axm0/nonlinear-var/actions/workflows/ci.yml)

Estimate one-day value at risk (VaR) for a portfolio of American options,
knock-out puts and variance swaps. Full revaluation prices every position
under 500 market scenarios. This project uses a cheap approximation to rank
the scenarios, then spends the numerical solver's time on the worst 25.

**Screening cut median time per date from 3.21 seconds to 268 milliseconds**
and matched full revaluation on all 100 evaluation dates. A neural network
was useful for a different task, estimating VaR when there's no time to
run the solver at all.

## Run a synthetic portfolio

[uv](https://docs.astral.sh/uv/) installs the Python environment. The demo
trains its own models and writes results to `synthetic_output/`. Run from
the repository root so it can read [the synthetic market](examples/synthetic_panel.csv).
No external market data is required.

```sh
uv sync --locked
uv run pytest -q
uv run python -m nlvar demo
```

## Where the speedup comes from

| Method | Median time per date | Mean VaR error | Worst error |
|---|---:|---:|---:|
| Full revaluation | 3,214 ms | Reference | Reference |
| Closed forms alone | 7 ms | 8.2% | 23.1% |
| Closed forms plus network | 20 ms | 0.27% | 1.54% |
| Screen with closed forms, reprice 25 | 268 ms | 0% | 0% |
| Screen with network, reprice 25 | 279 ms | 0% | 0% |

The faster screen uses closed-form prices alone. They can be poor estimates
of individual losses while still ranking the worst scenarios well enough.
Timings use 20 dates and five repeats on an Apple M4 Max. Errors compare
with the same solver on a simulated book across 100 historical dates.

## What can go wrong?

An inaccurate ranking can leave a large loss outside the selected set.
[Stress tests](REPORT.md#when-the-surrogate-is-wrong) deliberately distort
prices and test an adaptive rule that reprices more scenarios when the
cutoff is uncertain. With random pricing errors, the rule reduced incorrect
VaR estimates from 858 to 1 across 4,800 runs. It can still miss.

A separate [backtest](REPORT.md#backtest) used the network alone across
2,450 trading days. Losses exceeded the 99% VaR estimate on 21 days with
volatility filtering and 38 days with plain historical scenarios.

## Reproduce the study

- [Full report](REPORT.md) includes timing comparisons, charts, stress
  tests, limitations and [commands for real data](REPORT.md#run-it).
- [Market data setup](docs/data.md) · [Pricing method](docs/method.md) ·
  [Baselines](docs/baselines.md) · [Fallback rule](docs/fallback.md)
- [Synthetic stress scenarios](experiments/README.md) cover selloffs,
  volatility jumps and single-stock shocks, including expected shortfall.
