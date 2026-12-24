"""What a risk manager asks next: Greeks, stress tests, who drives VaR, and why it moved."""

from itertools import permutations

import numpy as np

from . import book, var
from .data import NAMES, STOCKS

SPOT_SHOCKS = (-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20)
VOL_SHOCKS = (-0.25, 0.0, 0.25, 0.50)


def greeks(pricer, state, spot_bump=0.01, vol_bump=0.01):
    """Dollar Greeks by stock for one date, before the delta hedge.

    delta: P&L for a 1% spot move. gamma: change in delta for a 1% move. vega: P&L for one
    volatility point. theta: P&L for one trading day.
    """
    flat = np.zeros((1, 1))
    rows = {}
    for j, name in enumerate(STOCKS):
        q = book._quantities(name)
        point = vol_bump / np.sqrt(state.atm[0, j])  # one volatility point as a log move

        def value(ret, dvol, elapsed=0.0, name=name, q=q):
            return float((book._options(pricer, name, state, flat + ret, flat + dvol, elapsed)
                          @ q)[0, 0])

        base = value(0.0, 0.0)
        up, down = value(np.log1p(spot_bump), 0.0), value(np.log1p(-spot_bump), 0.0)
        rows[name] = {
            "delta": (up - down) / (2 * spot_bump) * 0.01,
            "gamma": (up - 2 * base + down) / spot_bump**2 * 1e-4,
            "vega": (value(0.0, np.log1p(point)) - value(0.0, np.log1p(-point))) / 2,
            "theta": value(0.0, 0.0, book.DAY) - base,
        }
    return rows


def stress(pricer, state):
    """Hedged book P&L on a grid of parallel spot and relative volatility shocks."""
    spot, vol = np.meshgrid(np.log1p(SPOT_SHOCKS), np.log1p(VOL_SHOCKS), indexing="ij")
    names = np.ones(len(NAMES))
    ret, dvol = (x.reshape(1, -1, 1) * names for x in (spot, vol))
    return book.pnl(pricer, state, ret, dvol).sum(-1).reshape(spot.shape)


def contributions(pricer, state, moves):
    """Loss by underlying in the scenario that sets VaR. The parts add up to VaR."""
    names = len(NAMES)
    pnl = book.pnl(pricer, state, moves[None, :, :names], moves[None, :, names:])[0]
    row = np.argsort(pnl.sum(-1))[var.VAR_RANK - 1]
    legs = len(book.TEMPLATE)
    parts = {n: -pnl[row, i * legs : (i + 1) * legs].sum() for i, n in enumerate(STOCKS)}
    return parts | {"SPX": -pnl[row, len(STOCKS) * legs :].sum()}


def explain(pricer, state, shocks, start, end):
    """Split the change in VaR between two dates into three causes.

    market: today's volatility surfaces and rate. window: shocks that entered and left the
    history. rescaling: the EWMA volatility used to filter those shocks. The effect of changing
    one input depends on the order, so each cause is averaged over all six orders (Shapley).
    The three parts add up exactly.
    """
    names = len(NAMES)
    vol = var.ewma_vol(shocks)
    cache = {}

    def value(market, window, rescaling):
        key = (market, window, rescaling)
        if key not in cache:
            rows = slice(window - var.WINDOW, window)
            moves = shocks[rows] * vol[rescaling] / vol[rows]
            pnl = book.pnl(pricer, state.at([market]), moves[None, :, :names],
                           moves[None, :, names:]).sum(-1)[0]
            cache[key] = float(var.tail(pnl)[0])
        return cache[key]

    causes = ("market", "window", "rescaling")
    effect = dict.fromkeys(causes, 0.0)
    for order in permutations(range(3)):
        at = [start] * 3
        for i in order:
            before = value(*at)
            at[i] = end
            effect[causes[i]] += (value(*at) - before) / 6
    return {"var_before": value(start, start, start), "var_after": value(end, end, end), **effect}
