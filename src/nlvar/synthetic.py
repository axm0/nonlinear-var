"""A made-up market, so the pipeline runs without any vendor data.

Nothing here is estimated from real prices. The parameters are round numbers chosen by hand, the
names are STOCK_1 to STOCK_5 and INDEX, and the dates start in 2101 so that no row can be taken
for a real one. Run `python -m nlvar.synthetic` to write examples/synthetic_panel.csv again.
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from .data import NAMES

FILE = Path("examples/synthetic_panel.csv")
LABELS = {name: "INDEX" if name == "SPX" else f"STOCK_{i + 1}" for i, name in enumerate(NAMES)}
DAYS = 1100
NOTE = "# SYNTHETIC DATA from a random number generator. Not market prices. MIT licence.\n"

START = np.array([100.0, 80.0, 120.0, 200.0, 60.0, 2000.0])
VOL = np.array([0.30, 0.34, 0.28, 0.28, 0.24, 0.17])  # long-run 30-day implied volatility
COMMON = np.array([0.6, 0.6, 0.6, 0.7, 0.6, 1.0])  # correlation with the market factor
PULL = 0.04  # daily speed at which log volatility returns to its long-run level
LEVERAGE = -0.045  # log volatility change for a one standard deviation return
VOL_NOISE = 0.03  # daily log volatility change unrelated to returns
REALISED = 0.85  # realised volatility as a fraction of implied
TAIL = 5  # degrees of freedom of the return shocks


def make(seed=2101, days=DAYS):
    """Daily closes, 30-day implied volatilities, and a short rate."""
    rng = np.random.default_rng(seed)
    unit = np.sqrt((TAIL - 2) / TAIL)  # gives the t shocks unit variance
    market = rng.standard_t(TAIL, days) * unit
    own = rng.standard_t(TAIL, (days, len(NAMES))) * unit
    noise = rng.standard_normal((days, len(NAMES)))
    shock = COMMON * market[:, None] + np.sqrt(1 - COMMON**2) * own
    log_vol = np.empty((days, len(NAMES)))
    log_spot = np.empty((days, len(NAMES)))
    level, price = np.log(VOL), np.log(START)
    for t in range(days):
        log_vol[t], log_spot[t] = level, price
        daily = REALISED * np.exp(level) / np.sqrt(252)
        price = price + daily * shock[t] - daily**2 / 2
        level = level + PULL * (np.log(VOL) - level) + LEVERAGE * shock[t] + VOL_NOISE * noise[t]
    rate = 0.03 + 0.01 * np.sin(2 * np.pi * np.arange(days) / 750)
    weekdays = (d for d in (date(2101, 1, 3) + timedelta(i) for i in range(2 * days))
                if d.weekday() < 5)
    columns = {"date": [next(weekdays) for _ in range(days)]}
    for j, name in enumerate(NAMES):
        columns[LABELS[name]] = np.exp(log_spot[:, j]).round(2)
        columns[f"{LABELS[name]}_iv"] = np.exp(log_vol[:, j]).round(4)
    return pl.DataFrame(columns | {"rate": rate.round(5)})


def read(path=FILE):
    """The example file with its columns renamed to the slots the book uses."""
    panel = pl.read_csv(path, comment_prefix="#", try_parse_dates=True)
    return panel.rename({f"{label}{end}": f"{name}{end}"
                         for name, label in LABELS.items() for end in ("", "_iv")})


def write(path=FILE):
    path.parent.mkdir(exist_ok=True)
    path.write_text(NOTE + make().write_csv())


if __name__ == "__main__":
    write()
