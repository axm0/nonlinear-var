"""A fixed, delta-hedged derivatives book and its one-day P&L under spot and volatility shocks.

The book is re-struck every day at the same moneyness and tenor, so its risk profile stays
comparable across the backtest. It was fixed before any VaR result was computed.
"""

from typing import NamedTuple

import numpy as np

from . import pde
from .data import DIVIDEND_YIELD, NAMES, STOCKS
from .surface import INDEX, STOCK, short_variance, theta, variance_strike

DAY = 1 / 252
NOTIONAL = 1e6  # dollars of stock per unit of quantity
WEIGHTS = {"AAPL": 1.0, "AMZN": 0.8, "GOOG": -0.5, "GS": 1.0, "IBM": 0.6}
# (kind, strike / spot, tenor in trading days, quantity)
TEMPLATE = (
    (pde.PUT, 0.95, 21, -1.0),
    (pde.PUT, 0.90, 63, -1.0),
    (pde.PUT, 1.00, 126, 0.5),
    (pde.PUT, 0.80, 252, 1.0),
    (pde.CALL, 1.05, 21, -1.0),
    (pde.CALL, 1.10, 63, -0.5),
    (pde.CALL, 1.00, 126, 0.5),
    (pde.CALL, 1.20, 252, 0.5),
    (pde.KO_PUT, 1.00, 63, 1.0),
    (pde.KO_PUT, 0.95, 126, -1.0),
)
# Index variance swaps: (tenor in trading days, vega notional in dollars per volatility point)
VARIANCE_SWAPS = ((21, -10_000.0), (126, 15_000.0))
POSITIONS = len(STOCKS) * len(TEMPLATE) + len(VARIANCE_SWAPS)


class State(NamedTuple):
    """Market inputs. Arrays are (dates, names); rate is (dates,)."""

    atm: np.ndarray
    vinf: np.ndarray
    rate: np.ndarray

    def at(self, rows):
        return State(self.atm[rows], self.vinf[rows], self.rate[rows])


def full_pricer(kind, *args):
    return pde.price(kind, *args, STOCK)


def _options(pricer, name, state, ret, dvol, elapsed):
    """Dollar value of each template option; ret and dvol are (dates, scenarios)."""
    j = NAMES.index(name)
    spot = np.exp(ret)
    v0 = short_variance(state.atm[:, j, None] * np.exp(2 * dvol), state.vinf[:, j, None])
    out = np.empty((*ret.shape, len(TEMPLATE)))
    for kind in (pde.PUT, pde.CALL, pde.KO_PUT):
        legs = [i for i, leg in enumerate(TEMPLATE) if leg[0] == kind]
        strike = np.array([TEMPLATE[i][1] for i in legs])
        tenor = np.array([TEMPLATE[i][2] for i in legs]) * DAY - elapsed
        value = pricer(
            kind, strike / spot[..., None], tenor, v0[..., None],
            state.vinf[:, j, None, None], state.rate[:, None, None], DIVIDEND_YIELD[name],
        )
        out[..., legs] = value * spot[..., None] * NOTIONAL
    return out


def _quantities(name):
    return np.array([leg[3] for leg in TEMPLATE]) * WEIGHTS[name]


def _variance_swaps(state, ret, dvol):
    j = NAMES.index("SPX")
    atm, vinf = state.atm[:, j, None], state.vinf[:, j, None]
    shocked = short_variance(atm * np.exp(2 * dvol), vinf)
    base = short_variance(atm, vinf)
    legs = []
    for days, vega in VARIANCE_SWAPS:
        t = days * DAY
        before = variance_strike(theta(t, base, vinf), INDEX)
        after = variance_strike(theta(t - DAY, shocked, vinf), INDEX)
        # Vega notional is per volatility point; variance notional = vega / (2 * strike vol).
        units = vega * 100 / (2 * np.sqrt(before / t))
        legs.append(units / t * (ret**2 + after - before))
    return np.stack(legs, -1)


def deltas(pricer, name, state, bump=0.005):
    flat = np.zeros((len(state.rate), 1))
    up = _options(pricer, name, state, flat + np.log1p(bump), flat, 0.0)
    down = _options(pricer, name, state, flat + np.log1p(-bump), flat, 0.0)
    return (up - down)[:, 0] / (2 * bump)


def today(pricer, state):
    """Value before the shock and hedge ratio of each template option, by stock."""
    flat = np.zeros((len(state.rate), 1))
    return {name: (_options(pricer, name, state, flat, flat, 0.0), deltas(pricer, name, state))
            for name in STOCKS}


def pnl(pricer, state, ret, dvol, base=None):
    """One-day P&L by position, (dates, scenarios, positions), each hedged with stock.

    ret and dvol are log changes in spot and ATM volatility, (dates, scenarios, names). `base` is
    the output of `today`; pass it to avoid pricing today's book again.
    """
    base = base or today(pricer, state)
    parts = []
    for j, name in enumerate(STOCKS):
        before, delta = base[name]
        after = _options(pricer, name, state, ret[..., j], dvol[..., j], DAY)
        hedge = delta[:, None] * np.expm1(ret[..., j])[..., None]
        parts.append((after - before - hedge) * _quantities(name))
    j = NAMES.index("SPX")
    parts.append(_variance_swaps(state, ret[..., j], dvol[..., j]))
    return np.concatenate(parts, -1)


def taylor_pnl(pricer, state, ret, dvol, spot_bump=0.01, vol_bump=0.02, cross=False):
    """Delta-gamma-vega-theta approximation, the usual shortcut for intraday VaR.

    `cross` adds the spot-volatility term (vanna) for four more prices per option.
    """
    parts = []
    flat = np.zeros((len(state.rate), 1))
    for j, name in enumerate(STOCKS):
        q = _quantities(name)
        base = _options(pricer, name, state, flat, flat, 0.0)
        up = _options(pricer, name, state, flat + np.log1p(spot_bump), flat, 0.0)
        down = _options(pricer, name, state, flat + np.log1p(-spot_bump), flat, 0.0)
        high = _options(pricer, name, state, flat, flat + vol_bump, 0.0)
        low = _options(pricer, name, state, flat, flat - vol_bump, 0.0)
        decay = _options(pricer, name, state, flat, flat, DAY) - base
        gamma = (up - 2 * base + down) / spot_bump**2
        vega = (high - low) / (2 * vol_bump)
        move = np.expm1(ret[..., j])[..., None]
        change = 0.5 * gamma * move**2 + vega * dvol[..., j, None] + decay
        if cross:
            corner = {(a, b): _options(pricer, name, state, flat + np.log1p(a * spot_bump),
                                       flat + b * vol_bump, 0.0) for a in (1, -1) for b in (1, -1)}
            vanna = (corner[1, 1] - corner[1, -1] - corner[-1, 1] + corner[-1, -1]) / (
                4 * spot_bump * vol_bump)
            change += vanna * move * dvol[..., j, None]
        parts.append(change * q)
    j = NAMES.index("SPX")
    parts.append(_variance_swaps(state, ret[..., j], dvol[..., j]))
    return np.concatenate(parts, -1)
