"""Filtered historical simulation, screened full revaluation, and VaR backtests."""

from typing import NamedTuple

import numpy as np
from scipy.stats import chi2

from . import book

WINDOW = 500
DECAY = 0.94
VAR_RANK = 5  # fifth-worst of 500 scenarios: 99% VaR
ES_COUNT = 12  # worst 2.5% of 500 scenarios, rounded down: 97.5% expected shortfall


def ewma_vol(x, decay=DECAY, warmup=60):
    """Volatility known before each day: element t uses observations up to t - 1.

    One element longer than x, so the last entry is the forecast for the next day.
    """
    var = np.empty((len(x) + 1, *x.shape[1:]))
    var[: warmup + 1] = np.square(x[:warmup]).mean(0)
    for t in range(warmup + 1, len(var)):
        var[t] = decay * var[t - 1] + (1 - decay) * np.square(x[t - 1])
    return np.sqrt(var)


def scenarios(shocks, day, filtered=True):
    """The WINDOW shocks before `day`, rescaled to that day's volatility when filtered."""
    vol = ewma_vol(shocks)
    past = shocks[day - WINDOW : day]
    return past * vol[day] / vol[day - WINDOW : day] if filtered else past


def tail(pnl):
    """(VaR, ES) as positive losses from scenario P&L in the last axis."""
    worst = np.sort(pnl, -1)[..., :ES_COUNT]
    return -worst[..., VAR_RANK - 1], -worst.mean(-1)


def screened_tail(fast, state, ret, dvol, budget=25, legs=slice(None)):
    """Exact tail risk for one date at a fraction of the cost.

    The fast pricer ranks every scenario and the PDE reprices only the `budget` worst. The
    result equals full revaluation whenever the true worst ES_COUNT scenarios are in that set.
    `margin` divides the gap between the tail boundary and the worst scenario left out
    by the largest fast-pricer error seen on the repriced set. Above 1, no excluded scenario
    could enter the tail unless its error were worse than any observed. `legs` selects positions.
    """
    if min(budget, ret.shape[1]) < ES_COUNT:
        raise ValueError(f"expected shortfall needs at least {ES_COUNT} scenarios and budget")
    rough = book.pnl(fast, state, ret, dvol)[..., legs].sum(-1)[0]
    order = np.argsort(rough)
    keep = order[:budget]
    exact = book.pnl(book.full_pricer, state, ret[:, keep], dvol[:, keep])[..., legs].sum(-1)[0]
    if len(keep) == len(rough):
        return (*tail(exact), np.inf)
    boundary = np.sort(exact)[ES_COUNT - 1]
    error = np.abs(exact - rough[keep]).max()
    margin = (rough[order[budget]] - boundary) / error if error else np.inf
    return (*tail(exact), margin)


class Settled(NamedTuple):
    var: float
    es: float
    margin: float  # infinite after full revaluation or with no error seen
    repriced: int  # scenarios valued with the PDE


def settle(rough, reprice, budget=25, threshold=1.0, checks=0, second=None, seed=0):
    """Reprice scenarios until no excluded one is close enough to the tail to matter.

    `rough` is the fast P&L of every scenario and `reprice(rows)` returns the exact P&L of some.
    Start with the `budget` worst by `rough`, the `budget` worst by `second` if given, and
    `checks` drawn at random from the rest. Then reprice every scenario whose rough P&L is less
    than `threshold` times the largest error seen so far above the tail boundary, and repeat
    until there are none. The end point is a margin of at least `threshold`, or full revaluation.
    """
    done = np.zeros(len(rough), bool)
    exact = np.empty(len(rough))
    todo = np.zeros(len(rough), bool)
    todo[np.argsort(rough)[:budget]] = True
    if second is not None:
        todo[np.argsort(second)[:budget]] = True
    if checks:
        rest = np.flatnonzero(~todo)
        rng = np.random.default_rng(seed)
        todo[rng.choice(rest, min(checks, len(rest)), replace=False)] = True
    while todo.any():
        exact[todo] = reprice(np.flatnonzero(todo))
        done |= todo
        boundary = np.sort(exact[done])[ES_COUNT - 1]
        error = np.abs(exact[done] - rough[done]).max()
        todo = ~done & (rough < boundary + threshold * error)
    margin = (rough[~done].min() - boundary) / error if error and not done.all() else np.inf
    return Settled(*tail(exact[done]), margin, int(done.sum()))


def settled_tail(fast, state, ret, dvol, legs=slice(None), second=None, **rule):
    """Tail risk for one date, repricing with the PDE until the tail is settled.

    `second` is another cheap pricer whose worst scenarios are repriced too. `rule` holds the
    other arguments of `settle`.
    """
    def total(pricer, rows=slice(None), base=None):
        return book.pnl(pricer, state, ret[:, rows], dvol[:, rows], base)[..., legs].sum(-1)[0]

    base = book.today(book.full_pricer, state)
    return settle(total(fast), lambda rows: total(book.full_pricer, rows, base),
                  second=None if second is None else total(second), **rule)


def kupiec(hits, p=0.01):
    """Likelihood-ratio test that the exception rate equals p. Returns (rate, p-value)."""
    n, x = len(hits), int(np.sum(hits))
    rate = x / n

    def loglik(prob):
        return (x * np.log(prob) if x else 0.0) + ((n - x) * np.log1p(-prob) if x < n else 0.0)

    return rate, float(chi2.sf(-2 * (loglik(p) - loglik(rate)), 1))


def christoffersen(hits):
    """Likelihood-ratio test that exceptions do not cluster on consecutive days (p-value)."""
    a, b = np.asarray(hits[:-1], int), np.asarray(hits[1:], int)
    counts = np.array([[np.sum((a == i) & (b == j)) for j in (0, 1)] for i in (0, 1)], float)

    def loglik(row, prob):
        return sum(c * np.log(q) for c, q in zip(row, (1 - prob, prob), strict=True) if c)

    pooled = counts[:, 1].sum() / counts.sum()
    split = [row[1] / row.sum() if row.sum() else 0.0 for row in counts]
    ratio = -2 * sum(loglik(r, pooled) - loglik(r, s) for r, s in zip(counts, split, strict=True))
    return float(chi2.sf(max(ratio, 0.0), 1))
