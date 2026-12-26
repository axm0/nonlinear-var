"""Rankers that need no trained network. The plan and the results are in docs/baselines.md."""

from itertools import product
from time import perf_counter

import numpy as np
import polars as pl
import torch

from . import book, pde, surrogate, var
from .data import DIVIDEND_YIELD, NAMES, STOCKS
from .screen_study import BOOKS, SCENARIO_SOLVES, TODAY_SOLVES, with_nets
from .surface import short_variance

GRIDS = {"grid 5x3": (5, 3), "grid 5x5": (5, 5)}
# PDE solves per date that each ranker needs on top of today's values and hedge ratios.
EXTRA = {"networks": 0, "closed forms": 0, "greeks": 5 * SCENARIO_SOLVES,
         "greeks, cross term": 9 * SCENARIO_SOLVES,
         **{name: a * b * SCENARIO_SOLVES for name, (a, b) in GRIDS.items()}}
BUDGET = 25
SAME_COST = TODAY_SOLVES + BUDGET * SCENARIO_SOLVES  # what the network screen spends
SCALES = (1, 2, 3)
# The full solver on fewer (space, time) steps than its 400 by 100.
COARSE = {"solver 200x25": (200, 25), "solver 100x12": (100, 12)}


def solves_alone(method):
    """PDE solves for a VaR without repricing.

    Networks and closed forms value today's book themselves. The Greeks need today's value but not
    the hedge ratios, which cancel their delta.
    """
    if not EXTRA[method]:
        return 0
    return EXTRA[method] + (SCENARIO_SOLVES if method.startswith("greeks") else TODAY_SOLVES)


def nodes(low, high, n):
    """Chebyshev points between low and high, ends included. Adds a last axis."""
    unit = -np.cos(np.pi * np.arange(n) / (n - 1))
    return (low + high)[..., None] / 2 + (high - low)[..., None] / 2 * unit


def basis(x, at):
    """Polynomial weights that take values at x (dates, points) to at (dates, scenarios)."""
    out = np.ones((*at.shape, x.shape[-1]))
    for i, j in product(range(x.shape[-1]), repeat=2):
        if i != j:
            out[..., i] *= (at - x[:, None, j]) / (x[:, None, i] - x[:, None, j])
    return out


def coarse(name):
    """The full pricer on a coarser grid, as a pricer for the book."""
    n, m = COARSE[name]
    return lambda kind, *inputs: pde.price(kind, *inputs, book.STOCK, n=n, m=m)


def closed(kind, *inputs):
    """The closed form without its floors, which would put a kink in the gap."""
    return surrogate.control(kind, *(torch.as_tensor(np.asarray(x, float)) for x in inputs)).numpy()


def grid_pnl(pricer, state, ret, dvol, base, shape):
    """Like `book.pnl`, but calls `pricer` only on a small spot-volatility grid per option.

    The gap between `pricer` and the closed form is interpolated by one polynomial through the
    grid, which spans the scenarios of each date.
    """
    parts = []
    for j, name in enumerate(STOCKS):
        before, delta = base[name]
        spot, vol = ret[..., j], dvol[..., j]
        atm, vinf, rate = state.atm[:, j, None], state.vinf[:, j, None], state.rate[:, None]
        y = nodes(vol.min(1), vol.max(1), shape[1])
        v0, v0_grid = (short_variance(atm * np.exp(2 * v), vinf) for v in (vol, y))
        after = np.empty((*spot.shape, len(book.TEMPLATE)))
        for i, (kind, strike, tenor, _) in enumerate(book.TEMPLATE):
            low = spot.min(1)
            if kind == pde.KO_PUT:
                low = np.maximum(low, np.log(strike * pde.BARRIER) + 1e-4)
            x = nodes(low, spot.max(1), shape[0])
            t, q = tenor * book.DAY - book.DAY, DIVIDEND_YIELD[name]
            at = (strike / np.exp(x)[:, :, None], t, v0_grid[:, None], vinf[..., None],
                  rate[..., None], q)
            gap = pricer(kind, *at) - closed(kind, *at)
            fill = np.einsum("dsa,dsb,dab->ds", basis(x, spot), basis(y, vol), gap)
            k = strike / np.exp(spot)
            value = closed(kind, k, t, v0, vinf, rate, q)
            if kind == pde.KO_PUT:
                value = np.where(k * pde.BARRIER < 1, np.maximum(value + fill, 0), 0)
            else:
                intrinsic = 1 - k if kind == pde.CALL else k - 1
                value = np.maximum(value + np.maximum(fill, 0), np.maximum(intrinsic, 0))
            after[..., i] = value * np.exp(spot) * book.NOTIONAL
        hedge = delta[:, None] * np.expm1(spot)[..., None]
        parts.append((after - before - hedge) * book._quantities(name))
    j = NAMES.index("SPX")
    parts.append(book._variance_swaps(state, ret[..., j], dvol[..., j]))
    return np.concatenate(parts, -1)


def rankers(nets):
    """P&L functions of (state, ret, dvol, today's exact values), by method."""
    full = book.full_pricer
    return {
        "networks": lambda s, r, v, base: book.pnl(with_nets(nets), s, r, v),
        "closed forms": lambda s, r, v, base: book.pnl(surrogate.closed_form, s, r, v),
        "greeks": lambda s, r, v, base: book.taylor_pnl(full, s, r, v),
        "greeks, cross term": lambda s, r, v, base: book.taylor_pnl(full, s, r, v, cross=True),
        **{name: lambda s, r, v, base, shape=shape: grid_pnl(full, s, r, v, base, shape)
           for name, shape in GRIDS.items()},
    }


def screened(rough, exact, budget):
    """(VaR, ES) after repricing the `budget` worst. Too few for the tail: the rest stay rough."""
    keep = np.argsort(rough)[:budget]
    if budget >= var.ES_COUNT:
        return var.tail(exact[keep])
    mixed = rough.copy()
    mixed[keep] = exact[keep]
    return var.tail(mixed)


def score(rough, exact, method):
    """Every measure of the plan for one day and book."""
    truth = np.array(var.tail(exact))
    order = np.argsort(rough)
    place = np.argsort(order)[np.argsort(exact)[: var.ES_COUNT]] + 1
    keep = order[:BUDGET]
    margin = ((rough[order[BUDGET]] - np.sort(exact[keep])[var.ES_COUNT - 1])
              / np.abs(exact[keep] - rough[keep]).max())
    row = {"margin": margin, "depth_var": int(place[: var.VAR_RANK].max()),
           "depth_es": int(place.max())}
    budgets = {"alone": 0, "fixed": BUDGET}
    if method in EXTRA:  # coarse solves cost less than full ones, so they have no count there
        budgets["same_cost"] = (SAME_COST - TODAY_SOLVES - EXTRA[method]) // SCENARIO_SOLVES
    for name, budget in budgets.items():
        gap = np.abs(np.array(screened(rough, exact, budget)) / truth - 1)
        row |= {f"{name}_var_error": gap[0], f"{name}_es_error": gap[1]}
    return row


def compare(state, shocks, days, nets, block=25):
    """One row per shock size, day, book, and method."""
    rows = []
    for scale, part in product(SCALES, np.split(days, range(block, len(days), block))):
        moves = scale * np.stack([var.scenarios(shocks, day) for day in part])
        inputs = state.at(part), moves[..., :len(NAMES)], moves[..., len(NAMES):]
        base = book.today(book.full_pricer, inputs[0])
        exact = book.pnl(book.full_pricer, *inputs, base)
        for method, run in rankers(nets).items():
            rough = run(*inputs, base)
            for (scope, legs), (d, day) in product(BOOKS.items(), enumerate(part)):
                rows.append({"scale": scale, "day": int(day), "scope": scope, "method": method}
                            | score(*(x[d][:, legs].sum(-1) for x in (rough, exact)), method))
        print("shocks times", scale, "days to", part[-1], flush=True)
    return pl.DataFrame(rows)


def summary(table):
    """Counts and errors by shock size and method, laid out as in the plan."""
    def wrong(part, column):
        return int((part[column] > 1e-9).sum())

    out = []
    for (scale, method), part in table.group_by(["scale", "method"], maintain_order=True):
        row = {"scale": scale, "method": method, "runs": len(part), "alone": {
            "pde_solves": solves_alone(method)}}
        for (scope,), sub in part.group_by(["scope"], maintain_order=True):
            row["alone"][scope] = {f"{r}_error_{f}": getattr(sub[f"alone_{r}_error"], f)()
                                   for r in ("var", "es") for f in ("mean", "max")}
        row["worst_25_repriced"] = {
            "pde_solves": SAME_COST + EXTRA[method], "wrong_var": wrong(part, "fixed_var_error"),
            "wrong_es": wrong(part, "fixed_es_error"),
            "margin_below_1": int((part["margin"] < 1).sum()), "min_margin": part["margin"].min(),
            **{f"{name}_{f}": getattr(part[name], f)()
               for name in ("depth_var", "depth_es") for f in ("mean", "max")}}
        row["same_cost"] = {
            "pde_solves": SAME_COST,
            "repriced": (SAME_COST - TODAY_SOLVES - EXTRA[method]) // SCENARIO_SOLVES,
            "wrong_var": wrong(part, "same_cost_var_error"),
            "wrong_es": wrong(part, "same_cost_es_error"),
            "var_error_mean": part["same_cost_var_error"].mean(),
            "var_error_max": part["same_cost_var_error"].max()}
        out.append(row)
    return out


def compare_coarse(state, shocks, days):
    """One row per day, book, and coarse grid."""
    rows = []
    for day in days:
        moves = var.scenarios(shocks, day)[None]
        inputs = state.at([day]), moves[..., :len(NAMES)], moves[..., len(NAMES):]
        exact = book.pnl(book.full_pricer, *inputs)[0]
        for name in COARSE:
            rough = book.pnl(coarse(name), *inputs)[0]
            rows += [{"day": int(day), "scope": scope, "method": name}
                     | score(*(x[:, legs].sum(-1) for x in (rough, exact)), name)
                     for scope, legs in BOOKS.items()]
    return pl.DataFrame(rows)


def coarse_summary(table):
    """Errors without repricing by book, and counts after repricing the worst 25."""
    out = {}
    for (method,), part in table.group_by(["method"], maintain_order=True):
        out[method] = {"alone": {
            scope: {f"{r}_error_{f}": getattr(sub[f"alone_{r}_error"], f)()
                    for r in ("var", "es") for f in ("mean", "max")}
            for (scope,), sub in part.group_by(["scope"], maintain_order=True)},
            "worst_25_repriced": {
                "runs": len(part), "wrong_var": int((part["fixed_var_error"] > 1e-9).sum()),
                "wrong_es": int((part["fixed_es_error"] > 1e-9).sum()),
                "margin_below_1": int((part["margin"] < 1).sum()),
                "min_margin": part["margin"].min()}}
    return out


def clock(state, shocks, days, nets, repeats):
    """Milliseconds per date of each method, one list entry per repeat.

    Every method runs on a date before the next date starts, and the order is reversed from one
    date to the next, so a change in the machine's load reaches all of them.
    """
    full, fast = book.full_pricer, with_nets(nets)

    def grid(*inputs):
        return grid_pnl(full, *inputs, book.today(full, inputs[0]), GRIDS["grid 5x3"])

    methods = {
        "full": lambda *x: book.pnl(full, *x),
        "greeks": lambda *x: book.taylor_pnl(full, *x),
        "closed forms": lambda *x: book.pnl(surrogate.closed_form, *x),
        "grid 5x3": grid,
        **{name: lambda *x, name=name: book.pnl(coarse(name), *x) for name in COARSE},
        "networks": lambda *x: book.pnl(fast, *x),
        "closed forms, then 25": lambda *x: var.screened_tail(surrogate.closed_form, *x),
        "networks, then 25": lambda *x: var.screened_tail(fast, *x),
    }
    spent = {name: np.zeros(repeats) for name in methods}
    for repeat in range(-1, repeats):  # the first pass compiles and is not counted
        for i, day in enumerate(days if repeat >= 0 else days[:1]):
            moves = var.scenarios(shocks, day)[None]
            inputs = state.at([day]), moves[..., :len(NAMES)], moves[..., len(NAMES):]
            for name in list(methods)[:: 1 if (i + repeat) % 2 else -1]:
                start = perf_counter()
                methods[name](*inputs)
                if repeat >= 0:
                    spent[name][repeat] += perf_counter() - start
    return {name: 1e3 * total / len(days) for name, total in spent.items()}


def daily(state, shocks, days, realised, network_var, block=16):
    """VaR without repricing on every day, tested against the published next-day P&L."""
    methods = {k: v for k, v in rankers({}).items() if k in ("closed forms", "grid 5x3")}
    risk = {name: [] for name in methods}
    vol = var.ewma_vol(shocks)
    for part in np.array_split(days, max(len(days) // block, 1)):
        moves = np.stack([shocks[d - var.WINDOW : d] * vol[d] / vol[d - var.WINDOW : d]
                          for d in part])
        inputs = state.at(part), moves[..., :len(NAMES)], moves[..., len(NAMES):]
        base = book.today(book.full_pricer, inputs[0])
        for name, run in methods.items():
            risk[name].append(var.tail(run(*inputs, base).sum(-1))[0])
    out = {}
    for name, value in ({"networks": [network_var]} | risk).items():
        value = np.concatenate(value)
        hits = realised < -value
        rate, p_rate = var.kupiec(hits)
        out[name] = {"exceptions": int(hits.sum()), "rate": rate, "kupiec_p": p_rate,
                     "christoffersen_p": var.christoffersen(hits), "mean_var": value.mean(),
                     "mean_gap_to_network_var": np.abs(value / network_var - 1).mean(),
                     "pde_solves": len(days) * solves_alone(name)}
    return out
