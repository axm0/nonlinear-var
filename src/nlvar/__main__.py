"""Command line: python -m nlvar COMMAND. Run with --help for the list of commands."""

import argparse
import json
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
import torch

from . import baselines, book, checks, data, pde, report, screen_study, surrogate, synthetic, var

RESULTS = Path("results")
DEMO = Path("synthetic_output")
KIND = {name: kind for kind, name in surrogate.KINDS.items()}


def record(name, payload):
    RESULTS.mkdir(exist_ok=True)
    if RESULTS == DEMO:
        payload = {"data": "SYNTHETIC, not market results", "result": payload}
    text = json.dumps(payload, indent=1)
    if RESULTS == DEMO:
        for real, label in synthetic.LABELS.items():
            text = text.replace(f'"{real}"', f'"{label}"')
    (RESULTS / f"{name}.json").write_text(text + "\n")
    if RESULTS != DEMO:  # the demo ends with a summary instead
        print(text)


def label(args):
    """Price the training and test sets with the PDE."""
    data.DATA.mkdir(parents=True, exist_ok=True)
    for kind, name in surrogate.KINDS.items():
        if args.kind and name != args.kind:
            continue
        for part, size, seed in (("train", args.samples, 1), ("test", args.test_samples, 99)):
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


def accuracy(risk, margins):
    """VaR and ES errors of each method against full revaluation."""
    full = np.array(risk["full"])
    out = {"mean_full_var": full[:, 0].mean()}
    for method in ("surrogate", "screened", "taylor"):
        gap = np.abs(np.array(risk[method]) / full - 1)
        out[method] = {"var_error_mean": gap[:, 0].mean(), "var_error_max": gap[:, 0].max(),
                       "es_error_mean": gap[:, 1].mean(), "es_error_max": gap[:, 1].max()}
    gap = np.abs(np.array(risk["screened"]) / full - 1)
    out["screened"]["dates_exact"] = int((gap < 1e-9).all(1).sum())
    out["screened"]["min_margin"] = float(np.min(margins))
    return out


def validate(args):
    """Surrogate, screened, and Taylor VaR against full PDE revaluation on the same dates.

    Scored on the whole book and on the stock options alone, because the index variance swaps
    have a closed form and carry much of the risk.
    """
    nets = surrogate.load()

    def fast(kind, *inputs):
        return surrogate.price(nets, kind, *inputs)

    dates, state, shocks = market()
    days = np.linspace(var.WINDOW, len(shocks) - 1, args.dates).astype(int)
    books = {"book": slice(None), "stock_options": slice(0, -len(book.VARIANCE_SWAPS))}
    methods = {
        "full": lambda *x: book.pnl(book.full_pricer, *x),
        "surrogate": lambda *x: book.pnl(fast, *x),
        "taylor": lambda *x: book.taylor_pnl(book.full_pricer, *x),
    }
    risk = {b: {m: [] for m in (*methods, "screened")} for b in books}
    margins = {b: [] for b in books}
    clock = dict.fromkeys((*methods, "screened"), 0.0)
    book.pnl(book.full_pricer, state.at([days[0]]), *split(shocks[None, :2]))  # compile
    for day in days:
        inputs = (state.at([day]), *split(var.scenarios(shocks, day)[None]))
        for name, run in methods.items():
            start = time.perf_counter()
            pnl = run(*inputs)[0]
            clock[name] += time.perf_counter() - start
            for b, legs in books.items():
                risk[b][name].append(var.tail(pnl[:, legs].sum(-1)))
        for b, legs in books.items():
            start = time.perf_counter()
            *tail, margin = var.screened_tail(fast, *inputs, legs=legs)
            clock["screened"] += (time.perf_counter() - start) / len(books)
            risk[b]["screened"].append(tuple(tail))
            margins[b].append(margin)
    by_date = {"date": dates[days]}
    for b, columns in (("book", "{}_{}"), ("stock_options", "{}_{}_stock_options")):
        for method, values in risk[b].items():
            by_date |= {columns.format(r, method): np.array(values)[:, i]
                        for i, r in enumerate(("var", "es"))}
    pl.DataFrame(by_date).write_csv(RESULTS / "validate_dates.csv", float_precision=4)
    record("validate", {
        "dates": len(days), "scenarios": var.WINDOW, "positions": book.POSITIONS,
        "ms_per_date": {m: 1e3 * t / len(days) for m, t in clock.items()},
        "speedup": {m: clock["full"] / t for m, t in clock.items() if m != "full"},
        **{b: accuracy(risk[b], margins[b]) for b in books},
    })


def screen(args):
    """Test the settling rule on good and wrong surrogates. See docs/fallback.md."""
    torch.set_num_threads(args.threads)
    dates, state, shocks = market()
    nets = surrogate.load()
    check, tuning = screen_study.pick_days(len(shocks) - 1)
    rows, setting = screen_study.tune(state, shocks, tuning, nets)
    print("chosen", setting, flush=True)
    stored = {}
    for kind, name in surrogate.KINDS.items():
        part = np.load(data.DATA / f"{name}_train.npz")
        stored[kind] = part["z"], part["y"]
    after = tuning[-1] + var.WINDOW
    table = screen_study.report(state, shocks, check, nets, stored, setting, after)
    table.write_parquet(data.DATA / "screen_study.parquet")
    record("screen_study", {
        "tuning_dates": [str(dates[tuning[0]]), str(dates[tuning[-1]])],
        "disjoint_dates": int((check >= after).sum()), "chosen": setting, "tuning": rows,
        "families": screen_study.group(table, ["family"]),
        "families_disjoint_dates": screen_study.group(table.filter("disjoint"), ["family"]),
        "cases": screen_study.group(table, ["family", "case", "size"]),
    })


def compare(args):
    """Rankers that need no network against the included ones. See docs/baselines.md."""
    dates, state, shocks = market()
    days, _ = screen_study.pick_days(len(shocks) - 1)
    table = baselines.compare(state, shocks, days, surrogate.load())
    pl.DataFrame({"date": dates[table["day"].to_numpy()]}).hstack(table.drop("day")).write_csv(
        RESULTS / "baselines_runs.csv", float_precision=6)
    daily = pl.read_csv(RESULTS / "backtest_daily.csv")
    record("baselines", {"methods": baselines.summary(table), "daily_backtest": baselines.daily(
        state, shocks, np.arange(var.WINDOW, len(shocks)), daily["pnl"].to_numpy(),
        daily["var_filtered"].to_numpy())})


def synthetic_market():
    """Use the made-up market, and write to synthetic_output/ instead of results/."""
    global RESULTS
    RESULTS, data.DATA = DEMO, DEMO / "data"
    data.DATA.mkdir(parents=True, exist_ok=True)
    synthetic.read().write_parquet(data.DATA / "panel.parquet")
    print("SYNTHETIC DATA. These are not market results.")


def coarse_solver(args):
    """The same solver on coarser grids, as a rival for the networks. See docs/baselines.md."""
    if args.synthetic:
        synthetic_market()
    dates, state, shocks = market()
    days = np.linspace(var.WINDOW, len(shocks) - 1, args.dates).astype(int)
    table = baselines.compare_coarse(state, shocks, days)
    pl.DataFrame({"date": dates[table["day"].to_numpy()]}).hstack(table.drop("day")).write_csv(
        RESULTS / "coarse_solver_runs.csv", float_precision=6)
    summary = baselines.coarse_summary(table)
    record("coarse_solver", {"dates": len(days), "methods": summary})
    for name, row in summary.items():
        print(f"{name}: mean VaR error {row['alone']['book']['var_error_mean']:.2%}, "
              f"wrong VaR after repricing 25 in {row['worst_25_repriced']['wrong_var']} of "
              f"{row['worst_25_repriced']['runs']} runs")


def time_methods(args):
    """Time every method of the README's first table side by side."""
    if args.synthetic:
        synthetic_market()
    _, state, shocks = market()
    days = np.linspace(var.WINDOW, len(shocks) - 1, args.dates).astype(int)
    spent = baselines.clock(state, shocks, days, surrogate.load(), args.repeats)
    rows = {}
    for name, ms in spent.items():
        faster = spent["full"] / ms
        rows[name] = {"ms_per_date": float(np.median(ms)), "runs_ms": ms.round(2).tolist(),
                      "speedup": float(np.median(faster)),
                      "speedup_range": [float(faster.min()), float(faster.max())]}
        print(f"{name:<22} {np.median(ms):8.1f} ms ({ms.min():.1f} to {ms.max():.1f}), "
              f"{np.median(faster):.1f}x ({faster.min():.1f} to {faster.max():.1f})")
    record("method_timing", {
        "dates": len(days), "repeats": args.repeats, "numba_threads": numba.get_num_threads(),
        "torch_threads": torch.get_num_threads(), "methods": rows})


def fresh_seeds(args):
    """The noise family of the fallback study again, with seeds that were not used for tuning."""
    torch.set_num_threads(args.threads)
    _, state, shocks = market()
    days, _ = screen_study.pick_days(len(shocks) - 1)
    setting = json.loads((RESULTS / "screen_study.json").read_text())["chosen"]
    table = screen_study.noise_again(state, shocks, days, surrogate.load(), setting, args.seeds)
    record("fresh_seeds", {"seeds": args.seeds, "setting": setting,
                           "rules": screen_study.group(table, ["family"]),
                           "cases": screen_study.group(table, ["case", "size"])})


def wrong_networks(args):
    """How wrong the knock-out networks of the fallback study are, on the normal test set."""
    torch.set_num_threads(args.threads)
    kind, name = pde.KO_PUT, surrogate.KINDS[pde.KO_PUT]
    test = np.load(data.DATA / f"{name}_test.npz")["z"]
    part = np.load(data.DATA / f"{name}_train.npz")
    stored = {kind: (part["z"], part["y"])}
    out = {"after_30_steps": [errors(screen_study.train_all(stored, 30, seed)[kind], kind, test)
                              for seed in range(3)],
           "faulty_sample": errors(screen_study.train_faulty(), kind, test)}
    _, state, shocks = market()
    days, _ = screen_study.pick_days(len(shocks) - 1)
    out["share_of_inputs_outside_training_range"] = {
        f"shocks times {k}": screen_study.outside_share(state, shocks, days, k) for k in (1, 3)}
    record("wrong_networks", out)


def small_checks(_):
    """Checks that need no market data. See src/nlvar/checks.py."""
    daily = pl.read_csv(RESULTS / "backtest_daily.csv")
    record("checks", {
        "european_time_step": checks.scheme(), "solver_grid_error": checks.grid_error(),
        "loss_over_shortfall": checks.shortfall(*(daily[c].to_numpy() for c in (
            "pnl", "var_filtered", "es_filtered")))})


def time_screen(args):
    """Time the fixed and the settled screen side by side on the validation dates.

    Both are checked against the full revaluation saved by `validate`.
    """
    _, state, shocks = market()
    check, _ = screen_study.pick_days(len(shocks) - 1)
    setting = json.loads((RESULTS / "screen_study.json").read_text())["chosen"]
    saved = pl.read_csv(RESULTS / "validate_dates.csv")
    published = {"book": saved["var_full", "es_full"].to_numpy(),
                 "stock_options": saved["var_full_stock_options",
                                        "es_full_stock_options"].to_numpy()}
    record("screen_timing", {
        "setting": setting, "threads": numba.get_num_threads(),
        "repeats": [screen_study.live(state, shocks, check, surrogate.load(), setting, published)
                    for _ in range(args.repeats)]})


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
    daily = {"date": dates[days + 1], "pnl": realised}
    for name, values in risk.items():
        daily |= {f"var_{name}": values[:, 0], f"es_{name}": values[:, 1]}
    RESULTS.mkdir(exist_ok=True)
    pl.DataFrame(daily).write_csv(RESULTS / "backtest_daily.csv", float_precision=2)
    record("backtest", report)


def explain(args):
    """Greeks, stress grid, VaR contributions, and the largest one-day VaR moves."""
    dates, state, shocks = market()
    nets = surrogate.load()

    def fast(kind, *inputs):
        return surrogate.price(nets, kind, *inputs)

    last = int(np.searchsorted(dates, np.datetime64(args.date))) if args.date else len(shocks)
    here = state.at([last])
    grid = report.stress(book.full_pricer, here)
    daily = pl.read_csv(RESULTS / "backtest_daily.csv")["var_filtered"].to_numpy()
    jumps = np.argsort(-np.abs(np.diff(daily)))[: args.moves] + var.WINDOW
    by_stock = report.greeks(book.full_pricer, here).values()
    record("explain", {
        "date": str(dates[last]),
        # Only the book's total is reported.
        "greeks": {k: sum(row[k] for row in by_stock) for k in ("delta", "gamma", "vega", "theta")},
        "stress": {f"{s:+.0%} spot": {f"{v:+.0%} vol": round(float(grid[i, j]))
                                      for j, v in enumerate(report.VOL_SHOCKS)}
                   for i, s in enumerate(report.SPOT_SHOCKS)},
        "var_by_name": report.contributions(fast, here, var.scenarios(shocks, last)),
        "largest_moves": [{"from": str(dates[d]), "to": str(dates[d + 1]),
                           **report.explain(fast, state, shocks, d, d + 1)}
                          for d in map(int, jumps)],
    })


def figures(_):
    from .figures import draw

    if RESULTS == DEMO:
        draw(RESULTS, RESULTS, "Synthetic data: ")
    else:
        draw(RESULTS, Path("docs"))


def demo(args):
    """The whole pipeline on the synthetic market, small enough for a laptop.

    Everything goes to synthetic_output/, including the networks, so nothing here can touch the
    included networks or the real results.
    """
    synthetic_market()
    surrogate.MODELS = DEMO / "models"
    small = argparse.Namespace(samples=args.samples, test_samples=1024, steps=args.steps,
                               threads=args.threads, dates=args.dates, moves=2, date=None)
    small.kind = None
    label(small)
    for small.kind in KIND:
        train(small)
    validate(small)
    backtest(small)
    explain(small)
    figures(small)
    check, test = (json.loads((DEMO / f"{name}.json").read_text())["result"]
                   for name in ("validate", "backtest"))
    for name in ("book", "stock_options"):
        part = check[name]
        print(f"{name}: mean VaR error {part['taylor']['var_error_mean']:.1%} with Greeks, "
              f"{part['surrogate']['var_error_mean']:.1%} with the small networks, exact after the "
              f"screen on {part['screened']['dates_exact']} of {check['dates']} dates")
    print(f"backtest: {test['filtered']['exceptions']} exceptions in {test['days']} days")
    print(f"Synthetic results are in {DEMO}/")


def main():
    parser = argparse.ArgumentParser(prog="nlvar")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch").set_defaults(run=lambda _: print(data.fetch()))
    sub = commands.add_parser("label")
    sub.add_argument("--samples", type=int, default=2**18)
    sub.add_argument("--test-samples", type=int, default=2**14)
    sub.add_argument("--kind", choices=KIND)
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
    sub = commands.add_parser("screen")
    sub.add_argument("--threads", type=int, default=8)
    sub.set_defaults(run=screen)
    commands.add_parser("baselines").set_defaults(run=compare)
    for name, run, dates in (("coarse-solver", coarse_solver, 100),
                             ("time-methods", time_methods, 20)):
        sub = commands.add_parser(name)
        sub.add_argument("--dates", type=int, default=dates)
        sub.add_argument("--synthetic", action="store_true", help="use the made-up market")
        if run is time_methods:
            sub.add_argument("--repeats", type=int, default=5)
        sub.set_defaults(run=run)
    sub = commands.add_parser("fresh-seeds")
    sub.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 106)))
    sub.add_argument("--threads", type=int, default=8)
    sub.set_defaults(run=fresh_seeds)
    sub = commands.add_parser("wrong-networks")
    sub.add_argument("--threads", type=int, default=8)
    sub.set_defaults(run=wrong_networks)
    commands.add_parser("checks").set_defaults(run=small_checks)
    sub = commands.add_parser("time-screen")
    sub.add_argument("--repeats", type=int, default=3)
    sub.set_defaults(run=time_screen)
    commands.add_parser("backtest").set_defaults(run=backtest)
    sub = commands.add_parser("explain")
    sub.add_argument("--date", help="YYYY-MM-DD, default the last date")
    sub.add_argument("--moves", type=int, default=5)
    sub.set_defaults(run=explain)
    commands.add_parser("figures").set_defaults(run=figures)
    sub = commands.add_parser("demo", help="run everything on the synthetic market")
    sub.add_argument("--samples", type=int, default=2**14)
    sub.add_argument("--steps", type=int, default=2_000)
    sub.add_argument("--dates", type=int, default=5)
    sub.add_argument("--threads", type=int, default=4)
    sub.set_defaults(run=demo)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
