"""Command line: python -m nlvar {fetch,label,train,study,validate,backtest,figures}"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import book, data, pde, surrogate, var

RESULTS = Path("results")
KIND = {name: kind for kind, name in surrogate.KINDS.items()}


def record(name, payload):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(payload, indent=1))


def label(args):
    """Price the training and test sets with the PDE."""
    for kind, name in surrogate.KINDS.items():
        for part, size, seed in (("train", args.samples, 1), ("test", 2**14, 99)):
            z = surrogate.sample(kind, size, seed)
            np.savez(data.DATA / f"{name}_{part}.npz", z=z, y=surrogate.label(kind, z)[0])


def errors(net, kind, z):
    """Absolute price errors against the PDE, in basis points of spot."""
    inputs = surrogate.physical(z)
    exact = pde.price(kind, *inputs, surrogate.STOCK)
    gap = np.abs(surrogate.price({kind: net}, kind, *inputs) - exact) * 1e4
    return {"mean_bp": gap.mean(), "p99_bp": np.quantile(gap, 0.99), "max_bp": gap.max()}


def train(args):
    torch.set_num_threads(args.threads)
    kind = KIND[args.kind]
    stored = np.load(data.DATA / f"{args.kind}_train.npz")
    net = surrogate.fit(kind, stored["z"], stored["y"], steps=args.steps)
    surrogate.save(net, kind)
    test = np.load(data.DATA / f"{args.kind}_test.npz")["z"]
    record(f"fit_{args.kind}", {"samples": len(stored["z"]), "steps": args.steps,
                                **errors(net, kind, test)})


def study(args):
    """Is a PDE derivative worth more than another PDE price, at the same number of solves?"""
    torch.set_num_threads(args.threads)
    kind = pde.PUT
    test = np.load(data.DATA / "american_put_test.npz")["z"]
    rows = []
    for points in (2**10, 2**12):
        solves = 13 * points
        z = surrogate.sample(kind, points, 7)
        y, grad = surrogate.label(kind, z, slopes=True)
        with_slopes = surrogate.fit(kind, z, y, grad, steps=args.steps)
        z = surrogate.sample(kind, solves, 7)
        prices_only = surrogate.fit(kind, z, surrogate.label(kind, z)[0], steps=args.steps)
        rows.append({"pde_solves": solves, "differential": errors(with_slopes, kind, test),
                     "prices_only": errors(prices_only, kind, test)})
    record("study", rows)


def market():
    dates, spot, atm, vinf, rate = data.load()
    shocks = np.concatenate(
        [np.diff(np.log(spot), axis=0), np.diff(np.log(atm), axis=0) / 2], axis=1
    )
    return dates, book.State(atm, vinf, rate), shocks


def split(shocks):
    names = len(data.NAMES)
    return shocks[..., :names], shocks[..., names:]


def validate(args):
    """Surrogate, screened, and Taylor VaR against full PDE revaluation on the same dates."""
    nets = surrogate.load()

    def fast(kind, *inputs):
        return surrogate.price(nets, kind, *inputs)

    _, state, shocks = market()
    days = np.linspace(var.WINDOW, len(shocks) - 1, args.dates).astype(int)
    out = {k: [] for k in ("full", "surrogate", "screened", "taylor")}
    clock = dict.fromkeys(out, 0.0)
    margins = []
    book.pnl(book.full_pricer, state.at([days[0]]), *split(shocks[None, :2]))  # compile
    for day in days:
        here = state.at([day])
        ret, dvol = split(var.scenarios(shocks, day)[None])
        start = time.perf_counter()
        out["full"].append(var.tail(book.pnl(book.full_pricer, here, ret, dvol).sum(-1)[0]))
        clock["full"] += time.perf_counter() - start
        start = time.perf_counter()
        out["surrogate"].append(var.tail(book.pnl(fast, here, ret, dvol).sum(-1)[0]))
        clock["surrogate"] += time.perf_counter() - start
        start = time.perf_counter()
        *risk, margin = var.screened_tail(fast, here, ret, dvol)
        out["screened"].append(tuple(risk))
        margins.append(margin)
        clock["screened"] += time.perf_counter() - start
        start = time.perf_counter()
        out["taylor"].append(
            var.tail(book.taylor_pnl(book.full_pricer, here, ret, dvol).sum(-1)[0]))
        clock["taylor"] += time.perf_counter() - start
    full = np.array(out["full"])
    report = {"dates": len(days), "scenarios": var.WINDOW, "positions": book.POSITIONS,
              "mean_full_var": full[:, 0].mean(),
              "ms_per_date_full": 1e3 * clock["full"] / len(days)}
    for method in ("surrogate", "screened", "taylor"):
        gap = np.abs(np.array(out[method]) / full - 1)
        report[method] = {
            "ms_per_date": 1e3 * clock[method] / len(days),
            "speedup": clock["full"] / clock[method],
            "var_error_mean": gap[:, 0].mean(), "var_error_max": gap[:, 0].max(),
            "es_error_mean": gap[:, 1].mean(), "es_error_max": gap[:, 1].max(),
        }
    report["screened"]["dates_exact"] = int(
        (np.abs(np.array(out["screened"]) / full - 1) < 1e-9).all(1).sum())
    report["screened"]["min_margin"] = float(np.min(margins))
    np.savez(data.DATA / "validate.npz", **{k: np.array(v) for k, v in out.items()})
    record("validate", report)


def backtest(_):
    """Daily 99% VaR against next-day P&L, plain and volatility-filtered."""
    nets = surrogate.load()

    def fast(kind, *inputs):
        return surrogate.price(nets, kind, *inputs)

    dates, state, shocks = market()
    days = np.arange(var.WINDOW, len(shocks))
    realised = np.empty(len(days))
    risk = {"filtered": np.empty((len(days), 2)), "plain": np.empty((len(days), 2))}
    vol = var.ewma_vol(shocks)
    prices = 0
    start = time.perf_counter()
    for block in np.array_split(np.arange(len(days)), max(len(days) // 16, 1)):
        here = state.at(days[block])
        past = np.stack([shocks[d - var.WINDOW : d] for d in days[block]])
        scale = np.stack([vol[d] / vol[d - var.WINDOW : d] for d in days[block]])
        actual = shocks[days[block]][:, None]
        for name, moves in (("filtered", past * scale), ("plain", past)):
            moves = np.concatenate([moves, actual], 1)
            pnl = book.pnl(fast, here, *split(moves)).sum(-1)
            risk[name][block] = np.stack(var.tail(pnl[:, :-1]), -1)
            realised[block] = pnl[:, -1]
            prices += moves.shape[0] * moves.shape[1] * (book.POSITIONS - 2)
    seconds = time.perf_counter() - start
    report = {"days": len(days), "first": str(dates[days[0] + 1]), "last": str(dates[-1]),
              "option_prices": prices, "seconds": seconds}
    for name, values in risk.items():
        hits = realised < -values[:, 0]
        rate, p_rate = var.kupiec(hits)
        rolling = np.convolve(hits, np.ones(250), "valid")
        report[name] = {
            "exceptions": int(hits.sum()), "rate": rate, "kupiec_p": p_rate,
            "christoffersen_p": var.christoffersen(hits), "worst_250_days": int(rolling.max()),
            "mean_var": values[:, 0].mean(),
            "loss_over_es_on_exceptions": float((-realised[hits] / values[hits, 1]).mean()),
        }
    np.savez(data.DATA / "backtest.npz", dates=dates[days + 1], realised=realised,
             **{f"var_{k}": v[:, 0] for k, v in risk.items()})
    record("backtest", report)


def figures(_):
    from .figures import draw

    draw(data.DATA, Path("docs"))


def main():
    parser = argparse.ArgumentParser(prog="nlvar", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch").set_defaults(run=lambda _: print(data.fetch()))
    sub = commands.add_parser("label")
    sub.add_argument("--samples", type=int, default=2**18)
    sub.set_defaults(run=label)
    sub = commands.add_parser("train")
    sub.add_argument("kind", choices=KIND)
    sub.add_argument("--steps", type=int, default=30_000)
    sub.add_argument("--threads", type=int, default=4)
    sub.set_defaults(run=train)
    sub = commands.add_parser("study")
    sub.add_argument("--steps", type=int, default=8_000)
    sub.add_argument("--threads", type=int, default=8)
    sub.set_defaults(run=study)
    sub = commands.add_parser("validate")
    sub.add_argument("--dates", type=int, default=100)
    sub.set_defaults(run=validate)
    commands.add_parser("backtest").set_defaults(run=backtest)
    commands.add_parser("figures").set_defaults(run=figures)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
