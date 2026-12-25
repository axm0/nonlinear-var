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
