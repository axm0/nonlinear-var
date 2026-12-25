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

Two corrections to the plan, added after the results. The plan itself is left as it was written:

- One basis point is 10 times the trained network's mean error on puts, not 14. It is 13 times on
  calls.
- The noise and bias cases use the same random seeds on the tuning and the validation dates, so only
  the dates are new for those two families. The results below include a repeat with new seeds.

Timing is its own command, `time-screen`, so that it can run on a quiet machine. It runs both screens
on every validation date, takes turns at which goes first, and reports only their ratio.

# Results

The chosen setting is threshold 1 with no random checks and no second opinion. **It fails pass mark 4,
so it is not in the default path.** `screened_tail` still reprices a fixed 25 scenarios and reports
the margin. The rule is available as `var.settled_tail`. All counts are in
[`results/screen_study.json`](../results/screen_study.json) and
[`results/screen_timing.json`](../results/screen_timing.json).

| Pass mark | Result | |
|---|---|---|
| 1. Exact with the included networks | 200 of 200 runs | pass |
| 2. At most 1.5 times the PDE solves | 1.00 times: 1,400 against 1,400 | pass |
| 3. Silent wrong VaR in at most 1% of runs per family | 1 of 4,800, 1 of 3,600, 0 of 3,200, 0 of 800 | pass |
| 4. At most half the silent errors of a fixed budget with the same cost | 2 against 0 | **fail** |

With the included networks the margin is never below 3.8, so the rule never reprices more. On one
machine, a Mac Mini with four threads, it took 1.00 times as long as the fixed budget in each of three
timed runs.

## Wrong surrogates, 100 validation dates

A run is one date and one book. "Silent" means wrong with a margin of at least 1.

| Family | Runs | Fixed 25: wrong VaR | of which silent | Rule: wrong VaR, all silent | Mean scenarios repriced by the rule |
|---|---:|---:|---:|---:|---:|
| Noise | 4,800 | 858 | 0 | 1 | 176 |
| Bias in one region | 3,600 | 3 | 1 | 1 | 55 |
| Undertrained | 3,200 | 0 | 0 | 0 | 31 |
| Outside the training range | 800 | 0 | 0 | 0 | 27 |

- The rule turned 859 of 861 wrong VaRs into exact ones. The two that were left are off by 7.0% and
  5.7%, and nothing warns about them.
- The fixed budget was wrong far more often, but its margin was below 1 in 860 of those 861 runs. So
  the alarm already worked. What was missing was someone to act on it.
- A fixed budget with the same cost on each case was wrong 24 times, always with a margin below 1.
  That is why the rule fails mark 4: it ends with a margin of at least 1 by design, so each of its
  errors is silent.
- Expected shortfall is less safe. The rule left it wrong without a warning in 53 of 12,400 runs. The
  fixed budget did so in 15, and was wrong with a warning in 1,595 more.
- On the 51 dates that share no scenario with the tuning dates, the picture is the same. Both silent
  VaR errors are among them: 1 of 2,448 noise runs and 1 of 1,836 bias runs.

The same random-error family again, on the same dates, with six seeds that were not used for tuning
(`nlvar fresh-seeds`, `results/fresh_seeds.json`):

| Random error | Runs | Fixed 25: wrong VaR / silent | Rule: wrong VaR, all silent | Fixed, same cost: wrong VaR / silent |
|---|---:|---:|---:|---:|
| Seeds 0 to 2, as above | 4,800 | 858 / 0 | 1 | 24 / 0 |
| Seeds 100 to 105 | 9,600 | 1,745 / 1 | 8 | 62 / 2 |

The verdict does not change: the rule has more silent errors than a fixed budget with the same cost. But
its worst silent error is larger here, 33% of VaR against 7% above. This repeat came after the results
above.

Where the fixed budget starts to fail:

| Wrong surrogate | Runs | Fixed 25: wrong VaR | Rule: wrong VaR |
|---|---:|---:|---:|
| Independent noise, 3 bp | 600 | 0 | 0 |
| Independent noise, 10 bp | 600 | 12 | 0 |
| Independent noise, 30 bp | 600 | 248 | 0 |
| Independent noise, 100 bp | 600 | 550 | 0 |
| Smooth error, up to 30 bp | 1,800 | 0 | 0 |
| Smooth error, 100 bp | 600 | 48 | 1 |
| Near the barrier, up to plus or minus 300 bp | 1,200 | 0 | 0 |
| Puts after a fall, up to plus or minus 300 bp | 1,200 | 0 | 0 |
| Calls after a rise, minus 300 bp | 200 | 3 | 1 |
| Calls after a rise, the other five sizes | 1,000 | 0 | 0 |
| 30 to 3,000 training steps | 3,000 | 0 | 0 |
| Faulty knock-out sample | 200 | 0 | 0 |
| Trained on a narrow range | 600 | 0 | 0 |
| Shocks times 3 | 200 | 0 | 0 |

The networks in the last two families were really wrong. After 30 steps the knock-out network is off
by 30 basis points on average and by up to 1,086, over three seeds. The one trained on the faulty sample
is off by up to 195. They still ranked the tail well enough. The last row is a weak test: tripling every
shock put only 0.8% of the option inputs outside the training range. `nlvar wrong-networks` measures
these four numbers.

## What each part buys

All four families together, 12,400 runs. The last column is for the included networks.

| Rule | Silent wrong VaR | Silent wrong shortfall | PDE solves per date, good surrogate |
|---|---:|---:|---:|
| Fixed 25 | 1 (and 860 with a warning) | 15 | 1,400 |
| Threshold 1, the chosen rule | 2 | 53 | 1,400 |
| Threshold 2 | 0 | 7 | 1,400 |
| Threshold 1, 10 random checks | 2 | 52 | 1,900 |
| Threshold 1, second opinion | 0 | 0 | 1,489 |

Random checks do not earn their cost. Ten of them add 36% more solves and removed no silent VaR
error. Threshold 2 left no silent VaR error either, but picking it now would be picking on the reporting
dates. The second opinion did best, but the plan said that a variant cannot rescue a failed mark. It
also has an advantage here: every error in these families was put into the network, and the closed
form does not have it. It needs its own test before it becomes a default.

## What still fails without a warning

One hidden scenario is enough. When the network gives one of the true worst five scenarios a median
P&L, VaR is wrong in 171 of 200 runs, by up to 43%, and the margin looks healthy in all of them.
Raising the threshold changes nothing, because the hidden scenario is never repriced. Ten random
checks found it in 3 of 171 runs, which is what chance gives: 10 of 475. The second opinion fixed all
171, but none of them when the closed form hid the same scenario. Only full revaluation is safe
against that.

## The network is not what makes the screen exact

The closed form alone, with no network, also gives the exact VaR in 200 of 200 runs with a fixed 25.
Expected shortfall is wrong in one run. Its margin is below 1 in 108 runs, so it cannot show that it is
right. The network buys a wide margin and an accurate VaR without any PDE, which the backtest needs.
On these dates the screened VaR did not need it. [baselines.md](baselines.md) compares the network with
other simple rankers.

## What to do with a low margin

If the margin is below 1, reprice all 500 scenarios. This was worked out after seeing the results, so
it has not had a fair test. On the runs above it would have left 1 silent wrong VaR and 15 silent
wrong shortfalls, against 2 and 53 for the rule. It would have repriced 163 scenarios on average with
wrong surrogates, against 94, and nothing extra with the included networks.
