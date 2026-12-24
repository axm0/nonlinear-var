"""SSVI implied-variance surface (Gatheral and Jacquier, 2014) and its Dupire local variance.

Total variance at log-moneyness k = ln(K/F) and ATM total variance theta:

    w(k, theta) = theta/2 * (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2))
    phi(theta)  = eta / sqrt(theta * (1 + theta))

eta * (1 + |rho|) <= 2 rules out butterfly arbitrage, and theta increasing in T rules out
calendar arbitrage. ATM variance mean-reverts from v0 to vinf at speed KAPPA.
"""

import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.special import ndtr

KAPPA = 3.0
LOCAL_VAR_CAP = 9.0  # SSVI local variance diverges off the money as t -> 0


class Skew(NamedTuple):
    rho: float
    eta: float


STOCK = Skew(-0.4, 0.9)
INDEX = Skew(-0.7, 1.1)


@njit(cache=True)
def theta(t, v0, vinf):
    return vinf * t + (v0 - vinf) * (1.0 - np.exp(-KAPPA * t)) / KAPPA


@njit(cache=True)
def total_variance(k, th, rho, eta):
    phi = eta / np.sqrt(th * (1.0 + th))
    return 0.5 * th * (1.0 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1.0 - rho * rho))


@njit(cache=True)
def local_variance(k, t0, t1, v0, vinf, rho, eta):
    """Dupire local variance averaged over [t0, t1]: (w(t1) - w(t0)) / (t1 - t0) / g(k).

    Off the money, SSVI's dw/dT blows up like 1/sqrt(t) at t = 0 but its integral does not, so
    the exact increment of w removes the largest discretisation error of the point formula.
    """
    late = total_variance(k, theta(t1, v0, vinf), rho, eta)
    early = total_variance(k, theta(t0, v0, vinf), rho, eta) if t0 > 0.0 else 0.0
    th = theta(0.5 * (t0 + t1), v0, vinf)
    phi = eta / math.sqrt(th * (1.0 + th))
    u = phi * k + rho
    root = math.sqrt(u * u + 1.0 - rho * rho)
    w = 0.5 * th * (1.0 + rho * phi * k + root)
    w_k = 0.5 * th * phi * (rho + u / root)
    w_kk = 0.5 * th * phi * phi * (1.0 - rho * rho) / root**3
    a = 1.0 - 0.5 * k * w_k / w
    g = a * a - 0.25 * w_k * w_k * (1.0 / w + 0.25) + 0.5 * w_kk
    if g <= 1e-10:
        return LOCAL_VAR_CAP
    return min(max((late - early) / (t1 - t0) / g, 1e-6), LOCAL_VAR_CAP)


@lru_cache
def _log_contract(skew: Skew):
    """Fair total variance of a variance swap as a function of theta.

    Carr-Madan: 2 * integral of out-of-the-money options / K^2. With a fixed skew the answer
    depends on theta alone, so one table prices every variance swap.
    """
    grid = np.geomspace(1e-5, 4.0, 400)
    out = np.empty_like(grid)
    for i, th in enumerate(grid):
        half = 14.0 * math.sqrt(th) + 6.0 * th
        k = np.linspace(-half, half, 8001)
        sd = np.sqrt(total_variance(k, th, *skew))
        d1 = -k / sd + 0.5 * sd
        strike = np.exp(k)
        call = ndtr(d1) - strike * ndtr(d1 - sd)
        otm = np.where(k > 0, call, call - 1.0 + strike)
        out[i] = 2.0 * np.trapezoid(otm / strike, k)
    return np.log(grid), np.log(out)


def variance_strike(th, skew: Skew):
    """Fair total variance (strike times maturity) for ATM total variance th."""
    x, y = _log_contract(skew)
    return np.exp(np.interp(np.log(th), x, y))


def atm_from_index(index_vol, skew: Skew, t=30 / 365):
    """ATM variance that makes the model's 30-day variance swap match a VIX-style index."""
    x, y = _log_contract(skew)
    return np.exp(np.interp(np.log(np.square(index_vol) * t), y, x)) / t


def short_variance(atm, vinf, t=30 / 365):
    """v0 such that theta(t)/t equals the observed 30-day ATM variance."""
    weight = (1.0 - math.exp(-KAPPA * t)) / (KAPPA * t)
    return np.maximum(vinf + (atm - vinf) / weight, 0.05 * atm)
