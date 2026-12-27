"""Synthetic stress diagnostic. Run with PYTHONPATH=src python experiments/stress.py."""
import numpy as np

from nlvar import baselines, book, var
from nlvar.data import NAMES


def scenario(seed, mode):
    rng = np.random.default_rng(seed)
    shape = (1, var.WINDOW, len(NAMES))
    common = rng.standard_t(5, (1, var.WINDOW, 1)).clip(-6, 6)
    spot = .015 * common + .012 * rng.standard_normal(shape)
    vol = -1.5 * spot + .03 * rng.standard_normal(shape)
    jump = rng.choice(var.WINDOW, 16, replace=False)
    if mode == "selloff":
        spot[:, jump] -= .12
        vol[:, jump] += .4
    elif mode == "decoupled":
        vol = rng.permutation(vol, axis=1)
        vol[:, jump] += .65
    elif mode == "single_name":
        spot[:, jump, 0] -= .24
        vol[:, jump, 0] += .55
    else:
        raise ValueError(mode)
    return spot, vol


def run():
    state = book.State(np.full((1, len(NAMES)), .07), np.full((1, len(NAMES)), .08),
                       np.array([.04]))
    base = book.today(book.full_pricer, state)
    print("mode,seed,scope,depth_var,depth_es,var_abs_error,es_abs_error,settled_n")
    for mode in ("selloff", "decoupled", "single_name"):
        for seed in (37, 71):
            moves = scenario(seed, mode)
            exact = book.pnl(book.full_pricer, state, *moves, base)[0]
            rough = book.pnl(baselines.closed, state, *moves, base)[0]
            for scope, legs in baselines.BOOKS.items():
                x, y = (a[:, legs].sum(-1) for a in (rough, exact))
                if not (np.isfinite(x).all() and np.isfinite(y).all()):
                    raise ValueError("nonfinite price")
                ranks = np.argsort(np.argsort(x))[np.argsort(y)[:var.ES_COUNT]] + 1
                kept = y[np.argsort(x)[:25]]
                gap = np.abs(np.subtract(var.tail(y), var.tail(kept)))
                adaptive = var.settle(x, y.__getitem__)
                print(mode, seed, scope, max(ranks[:var.VAR_RANK]), max(ranks),
                      *gap, adaptive.repriced, sep=",", flush=True)


if __name__ == "__main__":
    run()
