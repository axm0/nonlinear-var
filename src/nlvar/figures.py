"""README figures, drawn from saved validation and backtest arrays."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, BLUE, ORANGE = "#1f2933", "#7b8794", "#2563a8", "#d9622b"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color="#e4e7eb", linewidth=0.7)
    ax.set_axisbelow(True)


def draw(source, target):
    target.mkdir(exist_ok=True)
    run = np.load(source / "backtest.npz")
    dates, pnl, risk = run["dates"], run["realised"] / 1e3, run["var_filtered"] / 1e3
    hit = pnl < -risk
    fig, ax = plt.subplots(figsize=(10, 4), dpi=160)
    ax.plot(dates, pnl, color=MUTED, linewidth=0.6, label="Next-day P&L")
    ax.plot(dates, -risk, color=BLUE, linewidth=1.1, label="99% VaR, volatility-filtered")
    label = f"Exceptions ({hit.sum()})"
    ax.scatter(dates[hit], pnl[hit], color=ORANGE, s=16, zorder=3, label=label)
    ax.set_ylabel("Thousand dollars", color=INK, fontsize=9)
    ax.set_title("One-day VaR against next-day P&L", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(target / "backtest.png")

    check = np.load(source / "validate.npz")
    full = check["full"][:, 0]
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=160)
    for name, colour, text in (("taylor", ORANGE, "Delta-gamma-vega-theta"),
                               ("surrogate", BLUE, "Neural surrogate")):
        error = 100 * (check[name][:, 0] / full - 1)
        ax.scatter(full / 1e3, error, s=18, color=colour, label=text, alpha=0.85, linewidth=0)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("Full-revaluation 99% VaR, thousand dollars", color=INK, fontsize=9)
    ax.set_ylabel("VaR error, %", color=INK, fontsize=9)
    ax.set_title("VaR error on each validation date", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(target / "var_error.png")
