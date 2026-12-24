"""Local-volatility finite-difference pricer. This is the full-revaluation benchmark.

Crank-Nicolson in log-spot with four implicit start-up steps (Rannacher). Early exercise uses
the Ikonen-Toivanen operator splitting, which keeps every step a single tridiagonal solve.
Spot is normalised to 1, so prices scale with spot and strikes are moneyness.
"""

import math

import numpy as np
from numba import njit, prange

from .surface import local_variance, theta

PUT, CALL, KO_PUT, EURO_PUT, EURO_CALL = 0, 1, 2, 3, 4
BARRIER = 0.8  # knock-out level as a fraction of strike


@njit(cache=True)
def _solve(kind, strike, t, v0, vinf, r, q, rho, eta, n, m):
    american = kind in (PUT, CALL)
    sign = 1.0 if kind in (CALL, EURO_CALL) else -1.0
    logk = math.log(strike)
    if kind == KO_PUT and strike * BARRIER >= 1.0:
        return 0.0

    width = 6.0 * math.sqrt(theta(t, v0, vinf)) + 0.05 + abs(r - q) * t
    lo, hi = min(-width, logk - 0.2 * width), max(width, logk + 0.2 * width)
    if kind == KO_PUT:
        lo = logk + math.log(BARRIER)
    # Put the strike, and for knock-outs also the barrier, exactly on a node.
    dx = (hi - lo) / n
    below = max(int(math.ceil((logk - lo) / dx)), 1)
    if kind == KO_PUT:
        dx = (logk - lo) / below
    x = logk + dx * (np.arange(n + 1) - below)
    s = np.exp(x)
    payoff = np.maximum(sign * (s - strike), 0.0)
    if kind == KO_PUT:
        payoff[0] = 0.0
    u, lam = payoff.copy(), np.zeros(n + 1)
    lower, diag, upper = np.zeros(n + 1), np.ones(n + 1), np.zeros(n + 1)
    rhs, cp, trial = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)

    # Quadratic grading puts more steps near expiry. The first two are split into halves.
    tau_old = 0.0
    for step in range(m + 2):
        if step < 4:
            tau = t * ((step + 1) / 2.0 / m) ** 2
            implicit = 1.0
        else:
            tau = t * ((step - 1.0) / m) ** 2
            implicit = 0.5
        dt = tau - tau_old
        t0, t1 = max(t - tau, 0.0), t - tau_old
        drift = (r - q) * 0.5 * (t0 + t1)
        if t0 < 1e-12:
            t0 = 0.0
        for i in range(1, n):
            a = 0.5 * local_variance(x[i] - drift, t0, t1, v0, vinf, rho, eta)
            b = r - q - a
            lo_c = a / dx**2 - 0.5 * b / dx
            up_c = a / dx**2 + 0.5 * b / dx
            mid = -2.0 * a / dx**2 - r
            explicit = lo_c * u[i - 1] + mid * u[i] + up_c * u[i + 1]
            rhs[i] = u[i] + (1.0 - implicit) * dt * explicit + dt * lam[i]
            lower[i] = -implicit * dt * lo_c
            upper[i] = -implicit * dt * up_c
            diag[i] = 1.0 - implicit * dt * mid
        df, dq = math.exp(-r * tau), math.exp(-q * tau)
        for j in (0, n):
            edge = max(sign * (s[j] * dq - strike * df), 0.0)
            rhs[j] = max(edge, payoff[j]) if american else edge
        if kind == KO_PUT:
            rhs[0] = 0.0

        cp[0], trial[0] = 0.0, rhs[0]
        for i in range(1, n):
            den = diag[i] - lower[i] * cp[i - 1]
            cp[i] = upper[i] / den
            trial[i] = (rhs[i] - lower[i] * trial[i - 1]) / den
        trial[n] = rhs[n]
        for i in range(n - 1, 0, -1):
            trial[i] -= cp[i] * trial[i + 1]
        if american:
            for i in range(1, n):
                new = max(lam[i] + (payoff[i] - trial[i]) / dt, 0.0)
                u[i] = trial[i] + dt * (new - lam[i])
                lam[i] = new
            u[0], u[n] = trial[0], trial[n]
        else:
            u[:] = trial
        tau_old = tau

    # Four-point Lagrange interpolation at spot = 1.
    j = min(max(int((0.0 - x[0]) / dx) - 1, 0), n - 3)
    z = (0.0 - x[j]) / dx
    value = (
        -u[j] * (z - 1) * (z - 2) * (z - 3) / 6
        + u[j + 1] * z * (z - 2) * (z - 3) / 2
        - u[j + 2] * z * (z - 1) * (z - 3) / 2
        + u[j + 3] * z * (z - 1) * (z - 2) / 6
    )
    if american:
        value = max(value, sign * (1.0 - strike))
    return max(value, 0.0)


@njit(parallel=True, cache=True)
def _batch(kind, strike, t, v0, vinf, r, q, rho, eta, n, m):
    out = np.empty(len(strike))
    for i in prange(len(strike)):
        out[i] = _solve(kind, strike[i], t[i], v0[i], vinf[i], r[i], q[i], rho, eta, n, m)
    return out


def price(kind, strike, t, v0, vinf, r, q, skew, n=400, m=100):
    """Prices per unit of spot. Arguments broadcast; work is split across CPU cores."""
    args = np.broadcast_arrays(*(np.asarray(a, float) for a in (strike, t, v0, vinf, r, q)))
    flat = [np.array(a).ravel() for a in args]
    return _batch(kind, *flat, *skew, n, m).reshape(args[0].shape)
