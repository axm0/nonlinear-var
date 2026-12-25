"""Does repricing until the tail is settled catch a surrogate that is wrong?

Every scenario is priced once with the PDE. Each wrong surrogate is then screened with every rule
against those exact values, so the rules are compared on identical inputs. The plan, with pass
marks, is in docs/fallback.md.
"""

from itertools import product
from math import ceil
from time import perf_counter

import numpy as np
import polars as pl

from . import book, pde, surrogate, var
from .data import NAMES

VALIDATION, TUNING = 100, 50
LAST_TUNING = 700  # tuning dates fall in the first 700 VaR dates
SETTINGS = [dict(threshold=t, checks=c, opinion=o)
            for t, c, o in product((1.0, 1.5, 2.0, 3.0), (0, 10, 25), (False, True))]
# Scored next to the chosen setting, to show what each extra part buys.
VARIANTS = {"margin 2": dict(threshold=2.0, checks=0, opinion=False),
            "margin 1, 10 random checks": dict(threshold=1.0, checks=10, opinion=False),
            "margin 1, second opinion": dict(threshold=1.0, checks=0, opinion=True)}
SCENARIO_SOLVES = book.POSITIONS - len(book.VARIANCE_SWAPS)
TODAY_SOLVES = 3 * SCENARIO_SOLVES  # today's value and two bumps for the hedge ratio
BOOKS = {"book": slice(None), "stock_options": slice(0, SCENARIO_SOLVES)}
BP = 1e-4


def pick_days(last):
    """Validation days as in `validate`, and tuning days that are not among them."""
    check = np.linspace(var.WINDOW, last, VALIDATION).astype(int)
    pool = np.setdiff1d(np.arange(var.WINDOW, var.WINDOW + LAST_TUNING), check)
    return check, pool[np.linspace(0, len(pool) - 1, TUNING).astype(int)]


def revalue(pricer, state, shocks, days, scale=1.0, block=25):
    """P&L by day, scenario, and position."""
    out = []
    for part in np.split(days, range(block, len(days), block)):
        moves = scale * np.stack([var.scenarios(shocks, day) for day in part])
        out.append(book.pnl(pricer, state.at(part), moves[..., :len(NAMES)],
                            moves[..., len(NAMES):]))
    return np.concatenate(out)


# Wrong surrogates ------------------------------------------------------------------------------

def with_nets(nets):
    return lambda kind, *inputs: surrogate.price(nets, kind, *inputs)


def smooth_noise(pricer, size, seed, waves=64, length=0.25):
    """Add a random smooth function of the network inputs with standard deviation `size`."""
    rng = np.random.default_rng(seed)
    terms = {k: (rng.normal(size=(waves, 6)) / length, rng.uniform(0, 2 * np.pi, waves))
             for k in surrogate.KINDS}

    def wrong(kind, strike, t, v0, vinf, r, q):
        price = pricer(kind, strike, t, v0, vinf, r, q)
        low, high = surrogate.bounds(kind)
        z = (np.log(strike), np.sqrt(t), np.log(v0) / 2, np.log(vinf) / 2, r, q)
        freq, phase = terms[kind]
        total = np.zeros(price.shape)
        for f, p in zip(freq, phase, strict=True):
            total += np.cos(p + sum(f[j] * (z[j] - low[j]) / (high[j] - low[j])
                                    for j in range(6)))
        return price + size * BP * np.sqrt(2 / waves) * total

    return wrong


def biased(pricer, region, size):
    """Shift the price inside one region of the inputs, fading in from its edge."""
    def wrong(kind, strike, t, *rest):
        price = pricer(kind, strike, t, *rest)
        if region == "near barrier" and kind == pde.KO_PUT:
            room = 1 / (strike * pde.BARRIER) - 1  # how far spot is above the barrier
            weight = np.where(room > 0, np.clip(1 - room / 0.10, 0, 1), 0)
        elif region == "puts after a fall" and kind == pde.PUT:
            weight = np.clip((strike - 1.05) / 0.05, 0, 1) * (t < 0.35)
        elif region == "calls after a rise" and kind == pde.CALL:
            weight = np.clip((0.95 - strike) / 0.05, 0, 1) * (t < 0.35)
        else:
            return price
        return price + size * BP * weight

    return wrong


def faulty_sample(n, seed):
    """The first version's knock-out sample: every second Sobol point goes near the barrier."""
    low, high = surrogate.bounds(pde.KO_PUT)
    points = surrogate.qmc.Sobol(6, seed=seed).random(n)
    points[::2, 0] = 1 - (1 - points[::2, 0]) ** 3
    return low + points * (high - low)


def train_all(stored, steps, seed, keep=lambda z: slice(None)):
    return {kind: surrogate.fit(kind, z[keep(z)], y[keep(z)], steps=steps, seed=seed)
            for kind, (z, y) in stored.items()}


def narrow(z):
    return (np.abs(z[:, 0]) < 0.15) & (z[:, 2] < np.log(0.40))


def outside_share(state, shocks, days, scale):
    """Share of option inputs outside the training range, without knock-outs past the barrier."""
    outside = total = 0

    def count(kind, strike, *rest):
        nonlocal outside, total
        k, t, v0, vinf, r, q = np.broadcast_arrays(strike, *rest)
        z = np.stack([np.log(k), np.sqrt(t), np.log(v0) / 2, np.log(vinf) / 2, r, q], -1)
        low, high = surrogate.bounds(kind)
        live = k * pde.BARRIER < 1 if kind == pde.KO_PUT else np.ones(k.shape, bool)
        outside += int((((z < low) | (z > high)).any(-1) & live).sum())
        total += int(live.sum())
        return np.zeros(k.shape)

    revalue(count, state, shocks, days, scale)
    return outside / total


def hide_one(rough, exact, seed):
    """Give one of the true worst five scenarios on each day the median P&L, on every leg."""
    rng = np.random.default_rng(seed)
    out = rough.copy()
    for d in range(len(out)):
        row = rng.choice(np.argsort(exact[d].sum(-1))[: var.VAR_RANK])
        out[d, row] = out[d, np.argsort(rough[d].sum(-1))[var.WINDOW // 2]]
    return out


def noise_cases(state, shocks, days, nets, seeds=range(3)):
    """The noise family: (family, case, size, seed, P&L by leg)."""
    good = with_nets(nets)
    base = revalue(good, state, shocks, days)
    quantity = np.concatenate([book._quantities(n) for n in book.STOCKS])
    for size, seed in product((3, 10, 30, 100), seeds):
        rough = base.copy()
        noise = np.random.default_rng([size, seed]).normal(size=(*rough.shape[:2], len(quantity)))
        rough[..., : len(quantity)] += noise * size * BP * book.NOTIONAL * quantity
        yield "noise", "independent", size, seed, rough
        yield ("noise", "smooth", size, seed,
               revalue(smooth_noise(good, size, seed), state, shocks, days))


def cheap_cases(state, shocks, days, nets):
    """The noise and bias families: (family, case, size, seed, P&L by leg)."""
    good = with_nets(nets)
    yield from noise_cases(state, shocks, days, nets)
    for region in ("near barrier", "puts after a fall", "calls after a rise"):
        for size in (-300, -100, -30, 30, 100, 300):
            yield "bias", region, size, 0, revalue(biased(good, region, size), state, shocks, days)


def train_faulty():
    z = faulty_sample(2**18, 1)
    return surrogate.fit(pde.KO_PUT, z, surrogate.label(pde.KO_PUT, z)[0], steps=30_000)


def trained_cases(state, shocks, days, nets, stored):
    """The undertrained family and networks trained on too narrow a range."""
    for steps, seed in product((30, 100, 300, 1000, 3000), range(3)):
        wrong = with_nets(train_all(stored, steps, seed))
        yield "undertrained", "few steps", steps, seed, revalue(wrong, state, shocks, days)
    yield ("undertrained", "faulty knock-out sample", 30_000, 0,
           revalue(with_nets(nets | {pde.KO_PUT: train_faulty()}), state, shocks, days))
    for seed in range(3):
        wrong = with_nets(train_all(stored, 10_000, seed, narrow))
        yield ("outside range", "trained on a narrow range", 10_000, seed,
               revalue(wrong, state, shocks, days))


# Scoring ---------------------------------------------------------------------------------------

def screen(rough, exact, second, setting, seed):
    """One rule on one day. An integer setting is a fixed budget."""
    if isinstance(setting, int):
        order = np.argsort(rough)
        keep = order[:setting]
        risk = var.tail(exact[keep])
        if setting >= len(rough):
            return *risk, np.inf, len(rough)
        gap = rough[order[setting]] - np.sort(exact[keep])[var.ES_COUNT - 1]
        return *risk, gap / np.abs(exact[keep] - rough[keep]).max(), setting
    return var.settle(rough, exact.__getitem__, threshold=setting["threshold"],
                      checks=setting["checks"], second=second if setting["opinion"] else None,
                      seed=seed)


def score(days, rough, exact, second, setting):
    """One row per day and book: wrong VaR, silent, size of the error, and scenarios repriced."""
    rows = []
    for (name, legs), (d, day) in product(BOOKS.items(), enumerate(days)):
        pick = [x[d][:, legs].sum(-1) for x in (rough, exact, second)]
        true = var.tail(pick[1])
        risk, shortfall, margin, repriced = screen(*pick, setting, int(day))
        error = abs(risk / true[0] - 1)
        wrong, es_wrong = error > 1e-9, abs(shortfall / true[1] - 1) > 1e-9
        rows.append({"day": int(day), "scope": name, "wrong": wrong,
                     "es_wrong": es_wrong, "silent": wrong and margin >= 1,
                     "es_silent": es_wrong and margin >= 1, "error": error, "margin": margin,
                     "repriced": repriced})
    return pl.DataFrame(rows)


def summary(table):
    return {
        "runs": len(table), "wrong_var": int(table["wrong"].sum()),
        "silent_wrong_var": int(table["silent"].sum()), "wrong_es": int(table["es_wrong"].sum()),
        "silent_wrong_es": int(table["es_silent"].sum()),
        "margin_below_1": int((table["margin"] < 1).sum()),
        "largest_silent_error": float(table.filter("silent")["error"].max() or 0.0),
        "mean_scenarios": float(table["repriced"].mean()),
        "max_scenarios": int(table["repriced"].max()),
        "full_revaluations": int((table["repriced"] == var.WINDOW).sum()),
        "mean_pde_solves": TODAY_SOLVES + SCENARIO_SOLVES * float(table["repriced"].mean()),
    }


def tune(state, shocks, days, nets):
    """Score every setting on the tuning dates. Returns the table and the chosen setting."""
    exact = revalue(book.full_pricer, state, shocks, days)
    second = revalue(surrogate.closed_form, state, shocks, days)
    good = revalue(with_nets(nets), state, shocks, days)
    wrong = [case[-1] for case in cheap_cases(state, shocks, days, nets)]
    rows = []
    for setting in [25, *SETTINGS]:
        name = setting if isinstance(setting, dict) else {"fixed": setting}
        bad = pl.concat([score(days, rough, exact, second, setting) for rough in wrong])
        clean = summary(score(days, good, exact, second, setting))
        rows.append(name | {"solves_good_surrogate": clean["mean_pde_solves"],
                            "wrong_good_surrogate": clean["wrong_var"], **summary(bad)})
    options = [r for r in rows if "fixed" not in r]
    fine = [r for r in options if r["silent_wrong_var"] <= 0.005 * r["runs"]]
    best = (min(fine, key=lambda r: r["solves_good_surrogate"]) if fine
            else min(options, key=lambda r: r["silent_wrong_var"]))
    return rows, {k: best[k] for k in ("threshold", "checks", "opinion")}


def report(state, shocks, days, nets, stored, setting, after):
    """Score the chosen setting and fixed budgets on the validation dates, case by case."""
    exact = revalue(book.full_pricer, state, shocks, days)
    second = revalue(surrogate.closed_form, state, shocks, days)
    good = revalue(with_nets(nets), state, shocks, days)
    hidden = hide_one(good, exact, 0)
    big = [revalue(p, state, shocks, days, 3.0)
           for p in (with_nets(nets), book.full_pricer, surrogate.closed_form)]

    def cases():
        yield "included networks", "", 0, 0, good, exact, second
        yield "closed form only", "", 0, 0, second, exact, second
        for case in cheap_cases(state, shocks, days, nets):
            yield *case, exact, second
        for case in trained_cases(state, shocks, days, nets, stored):
            yield *case, exact, second
        yield "outside range", "shocks times 3", 3, 0, *big
        yield "built to defeat it", "network hides one scenario", 1, 0, hidden, exact, second
        yield ("built to defeat it", "closed form hides it too", 1, 0, hidden, exact,
               np.where(hidden != good, hidden, second))

    tables = []
    for family, case, size, seed, rough, truth, other in cases():
        settled = score(days, rough, truth, other, setting)
        rules = {"fixed 25": 25, "settled": setting,
                 "fixed, same cost": min(ceil(settled["repriced"].mean()), var.WINDOW),
                 **VARIANTS}
        for rule, value in rules.items():
            table = settled if rule == "settled" else score(days, rough, truth, other, value)
            tables.append(table.with_columns(
                pl.lit(family).alias("family"), pl.lit(case).alias("case"),
                pl.lit(size).alias("size"), pl.lit(seed).alias("seed"), pl.lit(rule).alias("rule")))
        print(family, case, size, seed, flush=True)
    return pl.concat(tables).with_columns((pl.col("day") >= after).alias("disjoint"))


def noise_again(state, shocks, days, nets, setting, seeds):
    """The noise family with other seeds, scored like the published one."""
    exact = revalue(book.full_pricer, state, shocks, days)
    tables = []
    for family, case, size, seed, rough in noise_cases(state, shocks, days, nets, seeds):
        settled = score(days, rough, exact, rough, setting)
        same = min(ceil(settled["repriced"].mean()), var.WINDOW)
        for rule, table in (("fixed 25", score(days, rough, exact, rough, 25)),
                            ("settled", settled),
                            ("fixed, same cost", score(days, rough, exact, rough, same))):
            tables.append(table.with_columns(
                pl.lit(family).alias("family"), pl.lit(case).alias("case"),
                pl.lit(size).alias("size"), pl.lit(rule).alias("rule")))
        print(case, size, seed, flush=True)
    return pl.concat(tables)


def live(state, shocks, days, nets, setting, published):
    """Run both screens with the real PDE calls: exact runs and seconds, side by side.

    `published` holds full-revaluation (VaR, ES) by book and day. Full revaluation is timed on
    every tenth day only.
    """
    fast = with_nets(nets)
    second = surrogate.closed_form if setting["opinion"] else None
    clock = dict.fromkeys(("full", "fixed", "settled"), 0.0)
    right = dict.fromkeys(("fixed", "settled"), 0)
    margins, timed = [], days[::10]
    revalue(book.full_pricer, state, shocks, days[:1])  # compile before the clock starts
    for d, day in enumerate(days):
        moves = var.scenarios(shocks, day)[None]
        inputs = state.at([day]), moves[..., :len(NAMES)], moves[..., len(NAMES):]
        if day in timed:
            start = perf_counter()
            book.pnl(book.full_pricer, *inputs)
            clock["full"] += (perf_counter() - start) * len(days) / len(timed)
        for scope, pick in BOOKS.items():
            for name in ("fixed", "settled")[:: 1 if day % 2 else -1]:  # take turns at going first
                start = perf_counter()
                if name == "fixed":
                    risk = var.screened_tail(fast, *inputs, legs=pick)
                else:
                    risk = var.settled_tail(fast, *inputs, legs=pick, second=second, seed=int(day),
                                            threshold=setting["threshold"],
                                            checks=setting["checks"])
                clock[name] += (perf_counter() - start) / len(BOOKS)
                right[name] += int((np.abs(np.array(risk[:2]) - published[scope][d]) < 1e-3).all())
                if name == "settled":
                    margins.append(risk.margin)
    return {"runs": len(days) * len(BOOKS), "exact": right, "min_margin": min(margins),
            "settled_over_fixed_time": clock["settled"] / clock["fixed"],
            "full_over_settled_time": clock["full"] / clock["settled"]}


def group(table, by):
    return [dict(zip([*by, "rule"], key, strict=True)) | summary(part)
            for key, part in table.group_by([*by, "rule"], maintain_order=True)]
