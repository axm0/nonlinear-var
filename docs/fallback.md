# A fallback for a wrong surrogate

The screen reprices the 25 scenarios that the surrogate ranks worst. If the surrogate ranks a bad
scenario too low, that scenario is never repriced and VaR is wrong. The screen reports a margin,
but nothing acts on it. This page tests a rule that does act on it.

## Plan, written before any run

**The rule.** Reprice a first set with the PDE. Take the largest surrogate error seen in that set.
Then reprice every scenario whose surrogate P&L lies within `threshold` times that error of the
tail boundary, which is the twelfth-worst exact P&L. Update the boundary and the error, and repeat
until no scenario is that close. The end point is a margin of at least `threshold`, or full
revaluation, which is always exact.

**The first set** can have three parts:

- the 25 worst scenarios by the surrogate, always;
- a few random scenarios from the rest, because the margin sees only errors on repriced scenarios;
- the 25 worst by the closed forms alone. The network adds a correction to a closed form, so the
  closed form is a second opinion that does not share the network's errors and needs no PDE.

**Settings to choose from.** Threshold 1, 1.5, 2, or 3. Random checks 0, 10, or 25. Closed-form
second opinion on or off. That is 24 settings.

**Dates.** Settings are chosen on 50 dates from 2017 to early 2020 that are not among the 100
validation dates. Results are reported on the 100 validation dates. Many early validation dates
share scenarios with the tuning dates, so the dates whose 500 scenarios come after every tuning
date are also reported alone. Each date is scored on the whole book and on the stock options
alone, which makes 200 runs for 100 dates.

**Wrong surrogates.** Sizes are in basis points of spot. One basis point is about 14 times the
trained network's mean error on puts and 3 times that on knock-outs.

| Family | Cases |
|---|---|
| Noise | Independent noise on each repriced option, and smooth random error in the pricer, which also reaches the hedge ratios. Standard deviation 3, 10, 30, 100. Three seeds. |
| Bias in one region | Knock-outs with spot within 10% of the barrier, puts after a fall of more than 5% with under 0.35 years left, and calls after the matching rise. Plus and minus 30, 100, 300. |
| Undertrained | All three networks trained for 30, 100, 300, 1,000, or 3,000 steps instead of 30,000, three seeds. Also a knock-out network trained on the faulty sample described in [method.md](method.md). |
| Outside the training range | Networks trained only on strikes within 15% of spot and short-term volatility below 40%, three seeds. Also the included networks with every shock multiplied by 3. |

Only the first two families are used to choose settings. The other two are new to the rule.

Two more cases are built to defeat it. In one, the network hides a single scenario from the true
worst five by giving it the median P&L. In the other, the closed form hides it too.

**Choosing a setting.** Among settings with a silent wrong VaR in at most 0.5% of the tuning runs
with wrong surrogates, take the one with the fewest PDE solves on the good surrogate. If there is
none, take the one with the fewest silent errors.

**What counts as failing without a warning.** VaR differs from full revaluation and the reported
margin is at least 1. For the adaptive rule every wrong VaR counts, because it always stops with a
margin of at least 1.

**Pass marks, on the 100 validation dates:**

1. With the included networks, VaR and expected shortfall are exact in all 200 runs.
2. With the included networks, it needs at most 1.5 times the PDE solves of the fixed budget.
3. VaR is wrong without a warning in at most 1% of runs in each of the four families.
4. In total it has at most half the silent errors of a fixed budget that spends the same average
   number of solves on the same case.

If it misses one, it stays out of the default path. The two cases built to defeat it have no pass
mark and are always reported.

## Added after tuning, before any validation result

On the tuning dates every setting got every VaR right, so the plan's rule comes down to cost. Four
settings tie at the lowest cost: thresholds 1, 1.5, 2, and 3 with no random checks and no second
opinion. The plan did not say how to break a tie. The one with the fewest solves on wrong surrogates
is threshold 1, and that is the setting judged against the pass marks.

Expected shortfall was not perfect. Threshold 1 got it wrong in 35 of 4,200 tuning runs. So the
validation tables also count silent errors in expected shortfall, and score three variants:
threshold 2, threshold 1 with 10 random checks, and threshold 1 with the second opinion. They show
what each part buys. They cannot rescue a failed pass mark.

Timing is its own command, `time-screen`, so that it can run on a quiet machine. It runs both screens
on every validation date, takes turns at which goes first, and reports only their ratio.
