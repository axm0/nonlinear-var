"""Small checks behind single numbers in the README and docs. None of them needs market data."""

from types import FunctionType

import numpy as np
from numba import njit

from . import pde, surrogate, var
from .closed_form import european, implied_sd
from .surface import STOCK, local_variance


def _tensors(*arrays):
    return [surrogate.torch.as_tensor(np.asarray(a, float)) for a in arrays]


def gap_summary(gap):
    gap = np.abs(gap) * 1e4  # basis points of spot
    return {"mean_bp": gap.mean(), "max_bp": gap.max()}


# The first version of the solver took the slope of total variance at the middle of each step ------

@njit
def point_variance(k, t0, t1, v0, vinf, rho, eta):
    mid, h = 0.5 * (t0 + t1), 0.5e-4 * (t0 + t1)
    return local_variance(k, mid - h, mid + h, v0, vinf, rho, eta)


def _rebuilt(function, **changed):
    """The same Python code as a compiled `function`, with some of the names it uses replaced.

    It needs a name of its own. With the old name, numba can link the solver it loads from its disk
    cache to this version.
    """
    source = function.py_func
    copy = FunctionType(source.__code__, {**source.__globals__, **changed})
    copy.__name__ = copy.__qualname__ = f"point{source.__name__}"
    return copy


def point_pricer():
    solve = njit(_rebuilt(pde._solve, local_variance=point_variance))
    batch = njit(parallel=True)(_rebuilt(pde._batch, _solve=solve))
    return FunctionType(pde.price.__code__, {**pde.price.__globals__, "_batch": batch},
                        argdefs=pde.price.__defaults__)


def scheme(count=2000, seed=0):
    """European options against the closed form, with the old and the current time step."""
    rng = np.random.default_rng(seed)
    inputs = (np.exp(rng.uniform(-0.4, 0.4, count)), rng.uniform(0.02, 1.0, count),
              rng.uniform(0.12, 1.0, count) ** 2, rng.uniform(0.15, 0.6, count) ** 2,
              rng.uniform(0, 0.06, count), rng.uniform(0, 0.05, count))
    k, t, v0, vinf, r, q = _tensors(*inputs)
    sd = implied_sd(k, t, v0, vinf, r, q, STOCK)
    out = {"prices": 2 * count}
    for name, price in (("slope_at_midpoint", point_pricer()), ("exact_increment", pde.price)):
        out[name] = gap_summary(np.concatenate([
            price(kind, *inputs, STOCK) - european(sign, k, t, r, q, sd).numpy()
            for kind, sign in ((pde.EURO_PUT, -1), (pde.EURO_CALL, 1))]))
    return out


def grid_error(count=512, seed=11, n=1600, m=1600):
    """The solver's own error: its normal grid against a very fine one, on the networks' inputs."""
    out = {"contracts_per_type": count, "fine_grid": [n, m]}
    for kind, name in surrogate.KINDS.items():
        inputs = surrogate.physical(surrogate.sample(kind, count, seed))
        out[name] = gap_summary(pde.price(kind, *inputs, STOCK)
                                - pde.price(kind, *inputs, STOCK, n=n, m=m))
    return out


# How large should losses beyond VaR be? ----------------------------------------------------------

def _ratios(draw, windows, ahead, rng):
    """Loss over expected shortfall for new draws after each window, and which exceed VaR."""
    ratio, hit = [], []
    for _ in range(windows // 1000):
        risk, shortfall = var.tail(draw(rng, (1000, var.WINDOW)))
        loss = -draw(rng, (1000, ahead))
        ratio.append(loss / shortfall[:, None])
        hit.append(loss > risk[:, None])
    return np.concatenate(ratio), np.concatenate(hit)


def shortfall(pnl, risk, expected, windows=60_000, ahead=50, trials=100_000, seed=0):
    """Loss over 97.5% expected shortfall on days beyond 99% VaR, against a correct model.

    A correct model is one whose 500 scenarios and next day are independent draws from the same
    distribution. The days beyond VaR are the worst 1%, so the average is above 1 even then.
    """
    rng = np.random.default_rng(seed)
    ratio = -pnl / expected
    seen = ratio[pnl < -risk]
    boot = rng.choice(seen, (trials, len(seen))).mean(1)
    out = {"exceptions": len(seen), "observed": seen.mean(),
           "observed_95_range": np.quantile(boot, (0.025, 0.975)).tolist(),
           "observed_worst_2.5%_of_days": np.sort(ratio)[-round(0.025 * len(ratio)):].mean()}
    draws = {"normal": lambda g, size: g.standard_normal(size)}
    for df in (6, 4, 3):
        draws[f"student t, {df} degrees"] = lambda g, size, df=df: g.standard_t(df, size)
    for name, draw in draws.items():
        ratios, hits = _ratios(draw, windows, ahead, rng)
        beyond = ratios[hits]
        groups = rng.choice(beyond, (trials, len(seen))).mean(1)
        out[name] = {"exceptions": int(hits.sum()), "mean": beyond.mean(),
                     "chance_of_observed_or_more": (groups >= seen.mean()).mean(),
                     "worst_2.5%_of_days": np.sort(ratios.ravel())[
                         -round(0.025 * ratios.size):].mean()}
    return out
