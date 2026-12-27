import numpy as np
import pytest

from nlvar import baselines, book, pde, surrogate, var
from nlvar.data import NAMES

STATE = book.State(np.full((1, len(NAMES)), 0.07), np.full((1, len(NAMES)), 0.08), np.array([0.04]))


def shocks(n, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    ret = 0.02 * scale * rng.standard_t(4, (1, n, len(NAMES)))
    return ret, -1.5 * ret + 0.03 * scale * rng.standard_normal(ret.shape)


def test_hedged_book_has_no_first_order_spot_risk():
    flat = np.zeros((1, 1, len(NAMES)))
    base = book.pnl(book.full_pricer, STATE, flat, flat)[0, 0]
    up = book.pnl(book.full_pricer, STATE, flat + 1e-3, flat)[0, 0]
    down = book.pnl(book.full_pricer, STATE, flat - 1e-3, flat)[0, 0]
    slope = np.abs(up - down)[:-2] / 2e-3  # dollars per 100% move, on $1M of stock
    assert np.isfinite(base).all()
    assert slope.max() < 0.02 * book.NOTIONAL


def test_taylor_agrees_with_full_revaluation_for_small_moves_only():
    def gap(scale):
        ret, dvol = shocks(40, scale)
        exact = book.pnl(book.full_pricer, STATE, ret, dvol).sum(-1)
        rough = book.taylor_pnl(book.full_pricer, STATE, ret, dvol).sum(-1)
        return np.abs(exact - rough).max()

    assert gap(0.1) < 0.02 * gap(2.0)


def test_screening_recovers_the_exact_tail_from_a_noisy_pricer():
    ret, dvol = shocks(200)
    exact = var.tail(book.pnl(book.full_pricer, STATE, ret, dvol).sum(-1)[0])

    def noisy(kind, strike, *rest):
        return book.full_pricer(kind, strike, *rest) + 2e-5 * np.sin(40 * strike)

    *screened, margin = var.screened_tail(noisy, STATE, ret, dvol, budget=40)
    assert screened == pytest.approx(exact, rel=1e-12)
    assert margin > 1


def test_filtering_uses_only_the_past():
    x = np.random.default_rng(1).standard_normal((700, 2))
    changed = x.copy()
    changed[600:] *= 50
    np.testing.assert_array_equal(var.ewma_vol(x)[:601], var.ewma_vol(changed)[:601])
    np.testing.assert_array_equal(var.scenarios(x, 600), var.scenarios(changed, 600))


def test_filtered_scenarios_scale_with_current_volatility():
    x = np.random.default_rng(2).standard_normal((900, 1))
    x[800:] *= 3
    assert var.scenarios(x, 899).std() > 2 * var.scenarios(x, 899, filtered=False).std()


def test_tail_uses_order_statistics():
    risk, shortfall = var.tail(-np.arange(500.0))
    assert risk == 495
    assert shortfall == np.arange(488, 500).mean()


def test_kupiec_known_values():
    hits = np.zeros(1000, bool)
    hits[:10] = True
    assert var.kupiec(hits) == (0.01, pytest.approx(1.0))
    hits[:20] = True  # LR = 7.827
    assert var.kupiec(hits)[1] == pytest.approx(0.00515, abs=2e-4)


def test_christoffersen_flags_clusters_only():
    spread, clustered = np.zeros(1000, bool), np.zeros(1000, bool)
    spread[::100] = True
    clustered[500:510] = True
    assert var.christoffersen(spread) > 0.5
    assert var.christoffersen(clustered) < 1e-6


def test_training_improves_on_the_closed_form_and_keeps_bounds():
    z = surrogate.sample(pde.PUT, 4096, 0)
    net = surrogate.fit(pde.PUT, z, surrogate.label(pde.PUT, z)[0], steps=600, batch=512)
    inputs = surrogate.physical(surrogate.sample(pde.PUT, 512, 5))
    exact = pde.price(pde.PUT, *inputs, surrogate.STOCK)
    learned = surrogate.price({pde.PUT: net}, pde.PUT, *inputs)
    control = pde.price(pde.EURO_PUT, *inputs, surrogate.STOCK)
    assert np.abs(learned - exact).mean() < 0.2 * np.abs(control - exact).mean()
    assert (learned >= inputs[0] - 1).all()


def noisy_day(size, seed=0):
    rng = np.random.default_rng(seed)
    exact = 1000 * rng.standard_t(4, 500)
    return exact, exact + size * rng.standard_normal(500)


def test_settling_repairs_a_tail_that_a_fixed_budget_gets_wrong():
    wrong = 0
    for seed in range(20):
        exact, rough = noisy_day(1500, seed)
        out = var.settle(rough, exact.__getitem__, threshold=2.0, seed=seed)
        assert (out.var, out.es) == pytest.approx(var.tail(exact), rel=1e-12)
        assert out.margin >= 2.0
        assert np.isfinite(out.margin) == (out.repriced < 500)
        wrong += var.tail(exact[np.argsort(rough)[:25]]) != var.tail(exact)
    assert wrong > 10


def test_settling_costs_nothing_extra_when_the_ranking_is_good():
    exact, rough = noisy_day(1)
    assert var.settle(rough, exact.__getitem__).repriced == 25
    assert var.settle(rough, exact.__getitem__, checks=10).repriced == 35


def test_settling_prices_each_scenario_once_and_can_reach_full_revaluation():
    exact, rough = noisy_day(1e5)
    seen = []

    def reprice(rows):
        seen.extend(rows)
        return exact[rows]

    out = var.settle(rough, reprice, checks=10)
    assert sorted(seen) == list(range(500))
    assert out.repriced == 500
    assert out.margin == np.inf
    assert (out.var, out.es) == var.tail(exact)


def test_a_second_opinion_finds_a_scenario_that_the_surrogate_hides():
    exact, rough = noisy_day(1)
    second = rough.copy()
    rough[np.argmin(exact)] = np.median(rough)
    assert var.settle(rough, exact.__getitem__).es != var.tail(exact)[1]  # no warning possible
    assert var.settle(rough, exact.__getitem__, second=second).es == var.tail(exact)[1]


def test_settled_tail_matches_full_revaluation():
    ret, dvol = shocks(120, seed=3)
    legs = slice(0, -2)
    exact = var.tail(book.pnl(book.full_pricer, STATE, ret, dvol)[..., legs].sum(-1)[0])
    out = var.settled_tail(surrogate.closed_form, STATE, ret, dvol, legs=legs, checks=5)
    assert (out.var, out.es) == pytest.approx(exact, rel=1e-12)
    assert 30 <= out.repriced <= 120


def counted(pricer):
    calls = []

    def count(kind, *inputs):
        calls.append(np.broadcast_shapes(*(np.shape(x) for x in inputs)))
        return pricer(kind, *inputs)

    return count, lambda: sum(int(np.prod(s)) for s in calls)


def test_grid_reproduces_full_revaluation_and_counts_its_solves():
    ret, dvol = shocks(200, 0.5, seed=8)
    base = book.today(book.full_pricer, STATE)
    exact = book.pnl(book.full_pricer, STATE, ret, dvol, base)
    pricer, solves = counted(book.full_pricer)
    rough = baselines.grid_pnl(pricer, STATE, ret, dvol, base, (5, 5))
    assert solves() == baselines.EXTRA["grid 5x5"]
    assert np.abs(rough - exact).max() < 2e-4 * book.NOTIONAL  # 2 basis points of spot
    # On its own points the interpolation is exact.
    x = np.array([[0.0, 1.0, 3.0]])
    np.testing.assert_allclose(baselines.basis(x, x)[0], np.eye(3), atol=1e-12)


def test_the_cross_term_improves_the_greeks_and_costs_what_the_table_says():
    ret, dvol = shocks(200, 0.5, seed=9)
    exact = book.pnl(book.full_pricer, STATE, ret, dvol)
    gaps = []
    for cross, name in ((False, "greeks"), (True, "greeks, cross term")):
        pricer, solves = counted(book.full_pricer)
        gaps.append(np.abs(book.taylor_pnl(pricer, STATE, ret, dvol, cross=cross) - exact).mean())
        assert solves() == baselines.solves_alone(name)
    assert gaps[1] < gaps[0]


def test_var_is_exact_once_the_true_worst_five_are_repriced():
    exact, rough = noisy_day(1500, 2)
    row = baselines.score(rough, exact, "networks")
    for budget in range(12, 200):
        risk, shortfall = baselines.screened(rough, exact, budget)
        assert (risk == var.tail(exact)[0]) == (budget >= row["depth_var"])
        assert np.isclose(shortfall, var.tail(exact)[1], rtol=1e-12) == (budget >= row["depth_es"])


def test_a_coarser_solver_is_close_and_finer_is_closer():
    ret, dvol = shocks(100, seed=10)
    exact = book.pnl(book.full_pricer, STATE, ret, dvol)
    gaps = [np.abs(book.pnl(baselines.coarse(name), STATE, ret, dvol) - exact).mean()
            for name in ("solver 200x25", "solver 100x12")]
    assert 0 < gaps[0] < gaps[1] < 1e-3 * book.NOTIONAL


def test_every_method_is_timed_on_every_repeat():
    rng = np.random.default_rng(11)
    moves = rng.standard_normal((var.WINDOW + 2, 2 * len(NAMES))) * 0.02
    state = book.State(*(np.repeat(x, len(moves) + 1, 0) for x in STATE))
    spent = baselines.clock(state, moves, np.array([var.WINDOW, var.WINDOW + 1]),
                            surrogate.load(), 2)
    assert all(ms.shape == (2,) and (ms > 0).all() for ms in spent.values())
    assert min(spent["full"]) > max(spent["closed forms, then 25"])


@pytest.mark.parametrize("budget", [12, 25])
def test_screening_all_scenarios(budget):
    ret, dvol = shocks(12)
    expected = var.tail(book.pnl(book.full_pricer, STATE, ret, dvol).sum(-1)[0])
    *actual, margin = var.screened_tail(book.full_pricer, STATE, ret, dvol, budget=budget)
    assert actual == pytest.approx(expected)
    assert margin == np.inf


def test_screening_rejects_incomplete_tail():
    ret, dvol = shocks(20)
    with pytest.raises(ValueError, match="at least 12"):
        var.screened_tail(book.full_pricer, STATE, ret, dvol, budget=11)
