import numpy as np
import pytest

from nlvar import pde, surrogate


@pytest.mark.parametrize("kind", list(surrogate.KINDS))
def test_shipped_networks_match_the_pde(kind):
    inputs = surrogate.physical(surrogate.sample(kind, 1024, 2024))
    exact = pde.price(kind, *inputs, surrogate.STOCK)
    gap = np.abs(surrogate.price(surrogate.load(), kind, *inputs) - exact) * 1e4
    assert gap.mean() < 0.4  # basis points of spot
    assert np.quantile(gap, 0.99) < 3


def test_training_samples_cover_every_corner():
    for kind in surrogate.KINDS:
        low, high = surrogate.bounds(kind)
        unit = (surrogate.sample(kind, 2**14, 1) - low) / (high - low)
        near = unit[unit[:, 0] > 0.9]
        for j in range(1, 6):
            share = np.histogram(near[:, j], bins=8, range=(0, 1))[0] / len(near)
            assert share.min() > 0.08  # an even spread is 0.125
