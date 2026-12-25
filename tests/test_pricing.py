import numpy as np
import pytest
import torch

from nlvar import checks, closed_form, pde, surface

FLAT = surface.Skew(0.0, 1e-6)
RNG = np.random.default_rng(3)
N = 300
K = np.exp(RNG.uniform(-0.4, 0.4, N))
T = RNG.uniform(0.02, 1.0, N)
V0 = RNG.uniform(0.12, 1.0, N) ** 2
VINF = RNG.uniform(0.15, 0.6, N) ** 2
R = RNG.uniform(0, 0.06, N)
Q = RNG.uniform(0, 0.05, N)


def tensors(*arrays):
    return [torch.as_tensor(np.asarray(a, float)) for a in arrays]


@pytest.mark.parametrize("skew", [surface.STOCK, surface.INDEX])
@pytest.mark.parametrize(("kind", "sign"), [(pde.EURO_PUT, -1), (pde.EURO_CALL, 1)])
def test_local_vol_pde_reproduces_the_implied_surface(skew, kind, sign):
    k, t, v0, vinf, r, q = tensors(K, T, V0, VINF, R, Q)
    sd = closed_form.implied_sd(k, t, v0, vinf, r, q, skew)
    exact = closed_form.european(sign, k, t, r, q, sd).numpy()
    gap = np.abs(pde.price(kind, K, T, V0, VINF, R, Q, skew) - exact) * 1e4
    assert gap.max() < 2.5  # basis points of spot


def test_american_put_matches_the_published_value():
    # S = K = 100, T = 1, r = 5%, sigma = 20%: 6.0904 from high-order trees.
    value = 100 * pde.price(pde.PUT, 1.0, 1.0, 0.04, 0.04, 0.05, 0.0, FLAT)
    assert value == pytest.approx(6.0904, abs=1e-3)


def test_american_put_call_symmetry():
    # McDonald and Schroder: C(S, K, r, q) = P(K, S, q, r) at flat volatility.
    call = pde.price(pde.CALL, K, T, 0.09, 0.09, R, Q, FLAT)
    put = K * pde.price(pde.PUT, 1 / K, T, 0.09, 0.09, Q, R, FLAT)
    assert np.abs(call - put).max() < 2e-5


def test_american_call_without_dividends_is_european():
    american = pde.price(pde.CALL, K, T, V0, VINF, R, 0.0, surface.STOCK)
    european = pde.price(pde.EURO_CALL, K, T, V0, VINF, R, 0.0, surface.STOCK)
    assert np.abs(american - european).max() < 2e-5


def test_early_exercise_adds_value_and_respects_intrinsic():
    american = pde.price(pde.PUT, K, T, V0, VINF, R, Q, surface.STOCK)
    european = pde.price(pde.EURO_PUT, K, T, V0, VINF, R, Q, surface.STOCK)
    assert (american >= european - 1e-6).all()
    assert (american >= K - 1).all()


def test_knock_out_put_matches_reiner_rubinstein():
    k, t, r, q = tensors(K, T, R, Q)
    exact = closed_form.knock_out_put(k, t, r, q, 0.3 * t.sqrt()).numpy()
    gap = np.abs(pde.price(pde.KO_PUT, K, T, 0.09, 0.09, R, Q, FLAT) - exact)
    assert gap.max() < 2e-5


def test_knock_out_put_is_worth_less_and_dies_at_the_barrier():
    knock_out = pde.price(pde.KO_PUT, K, T, V0, VINF, R, Q, surface.STOCK)
    vanilla = pde.price(pde.EURO_PUT, K, T, V0, VINF, R, Q, surface.STOCK)
    assert (knock_out <= vanilla + 1e-5).all()
    assert pde.price(pde.KO_PUT, 1 / pde.BARRIER, 0.5, 0.09, 0.09, 0.0, 0.0, FLAT) == 0


def test_solver_error_falls_with_the_grid():
    args = (pde.PUT, K, T, V0, VINF, R, Q, surface.STOCK)
    fine = pde.price(*args, n=1600, m=400)
    coarse, medium = (np.abs(pde.price(*args, n=n, m=n // 4) - fine).mean() for n in (200, 400))
    assert medium < 0.5 * coarse


@pytest.mark.parametrize("skew", [surface.STOCK, surface.INDEX])
def test_surface_has_no_static_arbitrage(skew):
    assert skew.eta * (1 + abs(skew.rho)) <= 2
    k = np.linspace(-1.5, 1.5, 301)[None]
    th = np.geomspace(1e-3, 1.0, 40)[:, None]
    w = surface.total_variance(k, th, *skew)
    assert (np.diff(w, axis=0) > 0).all()  # calendar spreads
    step = k[0, 1] - k[0, 0]
    w1 = (w[:, 2:] - w[:, :-2]) / (2 * step)
    w2 = (w[:, 2:] - 2 * w[:, 1:-1] + w[:, :-2]) / step**2
    w, k = w[:, 1:-1], k[:, 1:-1]
    density = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2
    assert (density > 0).all()  # butterflies


def test_variance_strike_is_the_variance_without_skew_and_above_it_with_skew():
    assert surface.variance_strike(0.04, FLAT) == pytest.approx(0.04, rel=1e-4)
    assert surface.variance_strike(0.04, surface.INDEX) > 0.044


def test_index_calibration_round_trip():
    t = 30 / 365
    atm = surface.atm_from_index(0.25, surface.INDEX)
    v0 = surface.short_variance(atm, 0.05)
    strike = surface.variance_strike(surface.theta(t, v0, 0.05), surface.INDEX) / t
    assert np.sqrt(strike) == pytest.approx(0.25, rel=1e-3)


def test_exact_increment_beats_the_slope_at_the_midpoint():
    out = checks.scheme(300)
    assert out["slope_at_midpoint"]["mean_bp"] > 0.8  # basis points of spot
    assert out["exact_increment"]["mean_bp"] < 0.08
