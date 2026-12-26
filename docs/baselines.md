# Does the screen need the network?

One date's option prices depend on only two numbers per scenario, the move in spot and the move in
volatility. So a small grid per option, or a Greeks expansion, could rank the scenarios without any
training. This page compares them with the network.

## Plan, written before any of these runs on the real dates

**What I already knew.** The fallback study had shown that the closed forms alone give an exact
screened VaR on all 100 dates. A separate check on the synthetic market had found that the closed
forms and the Greeks expansion rank well enough there too, and that a grid of 15 points per option
gives about the same VaR error as the network. So I expect the simple methods to do well.

**The same for every method.** The 100 validation dates, the 500 scenarios of each date, the 52
positions, VaR as the fifth-worst result, and expected shortfall as the mean of the worst twelve.
Each date is scored on the whole book and on the stock options alone, which makes 200 runs. A result
is wrong if it differs from full revaluation by more than one part in a billion.

**Methods.** Solves are counted per date for the 50 options. The screen always needs 150 for today's
values and hedge ratios. The last column is what the ranker needs on top.

| Method | What it does | Extra solves |
|---|---|---:|
| Included networks | Closed form plus the trained correction | 0 |
| Closed forms alone | The same without the correction | 0 |
| Greeks | Delta, gamma, vega, and theta, as in the first table of the README | 250 |
| Greeks with cross term | The same plus the spot-volatility cross term, which many desks include | 450 |
| 5 by 3 grid | The solver at 5 spot and 3 volatility points per option | 750 |
| 5 by 5 grid | The solver at 5 spot and 5 volatility points per option | 1,250 |

**The grids.** For each option and date, the points are Chebyshev points, ends included, between the
smallest and the largest log move of that stock among the date's scenarios. For knock-outs the spot
range stops at the barrier. At each point the closed form is subtracted from the solver's price. The
gap is interpolated with one polynomial through all points, and the closed form is added back. The
price is then floored as the network's is. I may correct bugs on the synthetic market. The layout does
not change after the first run on the real dates.

**What is measured.**

1. *No repricing.* Mean and largest relative error in VaR and shortfall.
2. *The worst 25 repriced.* Wrong VaR, wrong shortfall, margins below 1, and the smallest margin. Also
   the depth: how many scenarios must be repriced, going down each ranking, to include the true worst
   five, which makes VaR exact, and the true worst twelve, which makes shortfall exact.
3. *The same total cost.* The network screen uses 1,400 solves. Rankers that need solves of their own
   get fewer scenarios to reprice: 20, 16, 10, and 0 in the order of the table. Below 12 the tail
   is filled up with the ranker's own values.
4. *Larger moves.* Part 2 again with every shock multiplied by 2 and by 3.
5. *The daily backtest.* VaR from the closed forms alone and from the 5 by 3 grid on all 2,450 days, with
   no repricing, against the same next-day P&L as the published backtest.

**How it will be read.** These are fixed now:

- If a simple ranker gets every VaR and shortfall right in part 2, the README says that the screen
  does not need the network.
- In part 1 a simple method matches the network if its mean VaR error is no larger on both the book
  and the stock options.
- If a grid matches, the README says so next to the network's own number, with the cost of both.
- All methods and all parts are reported, whatever they show.

# Results

`uv run python -m nlvar baselines` makes every number below. They are in
[`results/baselines.json`](../results/baselines.json), and by run in
[`results/baselines_runs.csv`](../results/baselines_runs.csv). Nothing was changed after the first run
on the real dates.

**The screen does not need the network.** Both grids got every VaR and shortfall right after repricing
25, and the closed forms got every VaR right and missed one shortfall. **For a VaR without repricing,
no simple method in the plan matched the network.** The 5 by 5 grid came closest, with about 1.7 times
its error. The solver on a coarser grid, which I [added later](#added-later-the-same-solver-on-a-coarser-grid),
did match it.

## No repricing

VaR error against full revaluation, 100 dates.

| Method | Solves per date | Book, mean / worst | Stock options, mean / worst |
|---|---:|---:|---:|
| Included networks | 0 | 0.27% / 1.5% | 0.45% / 1.4% |
| Closed forms alone | 0 | 8.2% / 23.1% | 13.0% / 32.2% |
| Greeks | 300 | 8.2% / 37.4% | 13.8% / 55.9% |
| Greeks with cross term | 500 | 8.4% / 35.2% | 13.4% / 59.4% |
| 5 by 3 grid | 900 | 0.98% / 5.3% | 1.6% / 18.0% |
| 5 by 5 grid | 1,400 | 0.48% / 5.0% | 0.72% / 5.2% |

Expected shortfall error, the same 100 dates:

| Method | Book, mean / worst | Stock options, mean / worst |
|---|---:|---:|
| Included networks | 0.12% / 0.4% | 0.16% / 0.8% |
| Closed forms alone | 6.5% / 16.2% | 10.1% / 22.9% |
| Greeks | 9.0% / 67.9% | 14.0% / 99.2% |
| Greeks with cross term | 9.0% / 68.2% | 14.0% / 100.7% |
| 5 by 3 grid | 0.77% / 6.4% | 1.1% / 13.0% |
| 5 by 5 grid | 0.31% / 2.3% | 0.43% / 3.3% |

On the synthetic market the 5 by 3 grid had been slightly better than the network, so that check did
not carry over. Real windows contain larger single moves, and the grid must stretch to reach them. I
did not tune the grid. A layout with more points near zero could do better.

The networks are not free either. Their training prices took 786,432 solves, as many as the 5 by 3 grid
needs for 874 dates.

## The worst 25 repriced

200 runs each: 100 dates, the book and the stock options.

| Ranker | Solves per date | Wrong VaR | Wrong shortfall | Margin below 1 | Smallest margin |
|---|---:|---:|---:|---:|---:|
| Included networks | 1,400 | 0 | 0 | 0 | 3.8 |
| Closed forms alone | 1,400 | 0 | 1 | 108 | 0.08 |
| Greeks | 1,650 | 0 | 4 | 150 | 0.02 |
| Greeks with cross term | 1,850 | 1 | 6 | 153 | 0.02 |
| 5 by 3 grid | 2,150 | 0 | 0 | 0 | 1.9 |
| 5 by 5 grid | 2,650 | 0 | 0 | 0 | 1.9 |

How many scenarios had to be repriced in the worst of the 200 runs:

| Ranker | For an exact VaR | For an exact shortfall |
|---|---:|---:|
| Included networks | 6 | 13 |
| Closed forms alone | 10 | 33 |
| Greeks | 13 | 488 |
| Greeks with cross term | 30 | 499 |
| 5 by 3 grid | 8 | 16 |
| 5 by 5 grid | 8 | 16 |

The Greeks fail on single very large stock moves. In one run they put a scenario from the true worst
twelve near the best end of the ranking.

## The same total cost

Every method spends 1,400 solves per date, 200 runs each.

| Method | Scenarios repriced | Wrong VaR | Wrong shortfall |
|---|---:|---:|---:|
| Included networks | 25 | 0 | 0 |
| Closed forms alone | 25 | 0 | 1 |
| Greeks | 20 | 0 | 16 |
| Greeks with cross term | 16 | 2 | 42 |
| 5 by 3 grid | 10 | 0 | 200 |
| 5 by 5 grid | 0 | 200 | 200 |

With 10 scenarios the grid's shortfall cannot be exact, because it averages twelve. With none repriced
the 5 by 5 grid is an approximation, with the errors of the first table.

## Larger moves

The worst 25 repriced, 200 runs for each shock size.

| Ranker | Times 2: wrong VaR / shortfall / margin below 1 | Times 3: the same |
|---|---:|---:|
| Included networks | 0 / 0 / 0 | 0 / 0 / 3 |
| Closed forms alone | 0 / 0 / 70 | 0 / 0 / 56 |
| Greeks | 3 / 24 / 187 | 1 / 36 / 198 |
| Greeks with cross term | 6 / 29 / 188 | 3 / 45 / 198 |
| 5 by 3 grid | 0 / 0 / 0 | 0 / 0 / 4 |
| 5 by 5 grid | 0 / 0 / 0 | 0 / 1 / 5 |

At twice the shocks each Greeks ranker had 2 wrong shortfalls with a margin above 1, so with no warning.
No wrong VaR was silent.

At 3 times the shocks the networks alone, with no repricing, were off by up to 25% on the stock options.

## The daily backtest

2,450 days, no repricing, volatility-filtered scenarios, against the published next-day P&L.

| VaR from | Exceptions | Kupiec p | Christoffersen p | Mean VaR | Mean gap to the network's VaR | Solves |
|---|---:|---:|---:|---:|---:|---:|
| Included networks | 21 | 0.47 | 0.17 | $65,117 | | 0 |
| Closed forms alone | 20 | 0.35 | 0.57 | $68,646 | 7.5% | 0 |
| 5 by 3 grid | 21 | 0.47 | 0.17 | $65,038 | 0.9% | 2,205,000 |

All three pass both tests, so the backtest's conclusion does not depend on the network. The closed forms'
VaR is off by several percent on a typical day, and the backtest is too coarse to notice. The grid's
solves for all 2,450 days equal about 88 dates of full revaluation.

## Added later: the same solver on a coarser grid

The plan left out an obvious rival: the full solver with fewer steps. I added it after all the results
above, and I had already seen its errors once before writing this section, so this is not a blind test.
It has two settings, 200 space and 25 time steps, and 100 and 12, instead of 400 and 100. I tried two
others first and left them out: 100 by 25 was off by 0.43% on average and 3.3% at worst, and 50 by 12 by
2.4% on average on ten dates.

| 100 dates | Book, mean / worst | Stock options, mean / worst | Time per date |
|---|---:|---:|---:|
| Included networks | 0.27% / 1.5% | 0.45% / 1.4% | 20 ms |
| Solver, 200 by 25 | 0.11% / 0.62% | 0.17% / 0.77% | 495 ms |
| Solver, 100 by 12 | 0.31% / 2.2% | 0.52% / 1.8% | 146 ms |

By the plan's rule the 200 by 25 solver matches the network without repricing, and beats it. The 100 by 12
solver just misses. Both also ranked well enough that repricing the worst 25 gave every VaR and shortfall
right in all 200 runs, with smallest margins of 21.7 and 5.1 against the network's 3.8. They need no
training. What the network has left is speed: it takes 20 ms per date.

`uv run python -m nlvar coarse-solver` makes these errors
([`results/coarse_solver.json`](../results/coarse_solver.json), by run in
[`results/coarse_solver_runs.csv`](../results/coarse_solver_runs.csv)).

## Time

`uv run python -m nlvar time-methods` runs every method in turn on 20 of the dates, five times, on an Apple
M4 Max with all cores ([`results/method_timing.json`](../results/method_timing.json)). The order is
reversed from one date to the next. The table has the median of the five runs and the range.

| Method | Time per date | Faster than full revaluation |
|---|---:|---:|
| Full revaluation | 3,214 ms (3,152 to 3,242) | |
| Closed forms, then the worst 25 | 268 ms (263 to 269) | 12.0x (12.0 to 12.1) |
| Networks, then the worst 25 | 279 ms (275 to 280) | 11.6x (11.5 to 11.6) |

The speedup comes from repricing 25 scenarios instead of 500. The network does not add to it. Both
commands accept `--synthetic`, which uses the made-up market and needs no price files.

## What the network adds

- A VaR in 20 ms with no solver call for a new date, within 0.27% on average. The closed forms take 7 ms
  and are off by 8.2%. A coarser solver is closer but takes 495 ms.
- A margin that stays above 1 on every date at the same 1,400 solves. With the closed forms the margin
  is below 1 in about half of the runs, so the result is right but nothing shows it. The 5 by 3 grid also
  keeps the margin above 1, for 54% more solves and no training.
