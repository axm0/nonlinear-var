import numpy as np
import pytest

from nlvar import book, report, var
from nlvar.data import NAMES

RNG = np.random.default_rng(4)
DAYS, N = 520, len(NAMES)
STATE = book.State(RNG.uniform(0.05, 0.09, (DAYS + 1, N)), np.full((DAYS + 1, N), 0.07),
                   np.full(DAYS + 1, 0.04))
SHOCKS = RNG.standard_normal((DAYS, 2 * N)) * np.repeat([0.015, 0.05], N)


def coarse(kind, *args):
    return book.pde.price(kind, *args, book.STOCK, n=100, m=25)


def test_explained_parts_add_up_to_the_change():
    out = report.explain(coarse, STATE, SHOCKS, 505, 510)
    parts = out["market"] + out["window"] + out["rescaling"]
    assert parts == pytest.approx(out["var_after"] - out["var_before"], rel=1e-9)
    still = report.explain(coarse, STATE, SHOCKS, 505, 505)
    assert [still[k] for k in ("market", "window", "rescaling")] == [0, 0, 0]


def test_contributions_add_up_to_var():
    moves = var.scenarios(SHOCKS, 510)
    here = STATE.at([510])
    total = var.tail(book.pnl(coarse, here, moves[None, :, :N], moves[None, :, N:]).sum(-1)[0])[0]
    parts = report.contributions(coarse, here, moves)
    assert sum(parts.values()) == pytest.approx(total, rel=1e-9)


def test_stress_grid_matches_direct_revaluation():
    here = STATE.at([510])
    grid = report.stress(book.full_pricer, here)
    ret = np.full((1, 1, N), np.log(0.9))
    dvol = np.full((1, 1, N), np.log(1.25))
    direct = book.pnl(book.full_pricer, here, ret, dvol).sum()
    i, j = report.SPOT_SHOCKS.index(-0.10), report.VOL_SHOCKS.index(0.25)
    assert grid[i, j] == pytest.approx(direct, rel=1e-9)


def test_greeks_predict_a_small_unhedged_move():
    here = STATE.at([510])
    row = report.greeks(book.full_pricer, here)["AAPL"]
    q = book._quantities("AAPL")
    flat = np.zeros((1, 1))
    move = np.log1p(0.01)
    change = (book._options(book.full_pricer, "AAPL", here, flat + move, flat, 0.0)
              - book._options(book.full_pricer, "AAPL", here, flat, flat, 0.0)) @ q
    assert change[0, 0] == pytest.approx(row["delta"] + row["gamma"] / 2, rel=0.01)
