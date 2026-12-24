"""Daily market panel: prices, 30-day implied-volatility indices, and a T-bill rate.

Volatility indices, SPX, and the 13-week T-bill index (IRX) come from public Cboe files. Stock
prices are read from user-supplied TradingView CSV exports in data/tradingview/, which are not
redistributed.
"""

import io
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl

from .surface import INDEX, STOCK, atm_from_index

DATA = Path("data")
CBOE = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
VOL_INDEX = {"AAPL": "VXAPL", "AMZN": "VXAZN", "GOOG": "VXGOG", "GS": "VXGS", "IBM": "VXIBM"}
STOCKS = tuple(VOL_INDEX)
NAMES = (*STOCKS, "SPX")
# Flat dividend yields. A production system would use a dividend curve per name.
DIVIDEND_YIELD = {"AAPL": 0.010, "AMZN": 0.0, "GOOG": 0.0, "GS": 0.021, "IBM": 0.042, "SPX": 0.016}


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "nlvar/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _cboe(symbol: str, name: str) -> pl.DataFrame:
    frame = pl.read_csv(io.BytesIO(_get(CBOE.format(symbol))))
    return frame.select(
        pl.col("DATE").str.to_date("%m/%d/%Y").alias("date"),
        pl.col("CLOSE" if "CLOSE" in frame.columns else frame.columns[-1])
        .cast(pl.Float64).alias(name),
    )


def _tradingview(symbol: str) -> pl.DataFrame:
    matches = sorted((DATA / "tradingview").glob(f"*_{symbol}, 1D*.csv"))
    if not matches:
        raise FileNotFoundError(f"export daily bars for {symbol} into {DATA / 'tradingview'}")
    frame = pl.read_csv(matches[-1], columns=["time", "close"])
    return frame.select(
        pl.from_epoch("time").dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York").dt.date().alias("date"),
        pl.col("close").alias(symbol),
    )


def _drop_bad_prints(name: str, floor: float = 0.55) -> pl.Expr:
    """Carry the last value over prints far below the trailing 60-day median.

    Cboe's AMZN index printed 5% to 10% for a week in March 2017 while the stock was quiet and
    the index had been near 17%. Only collapses are treated as errors, since spikes can be real.
    """
    typical = pl.col(name).rolling_median(60).shift(1)
    bad = (pl.col(name) < floor * typical).fill_null(False)
    return pl.when(bad).then(None).otherwise(pl.col(name)).forward_fill()


def fetch() -> pl.DataFrame:
    """Join every source on trading days and cache the panel as Parquet."""
    panel = _cboe("SPX", "SPX").join(_cboe("VIX", "SPX_iv"), on="date")
    for stock, index in VOL_INDEX.items():
        panel = panel.join(_tradingview(stock), on="date").join(
            _cboe(index, f"{stock}_iv"), on="date"
        )
    rates = _cboe("IRX", "rate").with_columns(pl.col("rate") / 1000).drop_nulls()
    panel = (
        panel.sort("date").join_asof(rates.sort("date"), on="date", strategy="backward")
        .with_columns(pl.col("^.*_iv$") / 100)
        .unique("date", keep="last").sort("date")
        .with_columns(_drop_bad_prints(f"{stock}_iv").alias(f"{stock}_iv") for stock in STOCKS)
    )
    if panel.null_count().sum_horizontal().item():
        raise ValueError("panel has gaps")
    panel.write_parquet(DATA / "panel.parquet")
    return panel


def load(window: int = 252):
    """Return (dates, spot, atm30, vinf, rate), arrays shaped (days, names).

    vinf, the level that ATM variance reverts to, is the trailing one-year median of 30-day ATM
    variance. It uses past data only.
    """
    panel = pl.read_parquet(DATA / "panel.parquet")
    panel = panel.with_columns(
        pl.Series(f"{n}_atm", atm_from_index(panel[f"{n}_iv"].to_numpy(),
                                              INDEX if n == "SPX" else STOCK))
        for n in NAMES
    )
    panel = panel.with_columns(
        pl.col(f"{n}_atm").rolling_median(window).alias(f"{n}_vinf") for n in NAMES
    ).drop_nulls()
    pick = lambda suffix: panel.select(f"{n}{suffix}" for n in NAMES).to_numpy()  # noqa: E731
    rate = np.maximum(panel["rate"].to_numpy(), 0.0)
    return panel["date"].to_numpy(), pick(""), pick("_atm"), pick("_vinf"), rate
