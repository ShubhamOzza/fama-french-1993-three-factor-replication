"""Figures for the notebook, README and project page. Static PNGs on a white surface (see vizstyle.py)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import vizstyle as V  # noqa: E402
from .config import ROOT  # noqa: E402
from .replicate import BM, SIZE  # noqa: E402

V.apply()
matplotlib.rcParams["axes.axisbelow"] = True
FIG = ROOT / "figures"
DIVERGING = LinearSegmentedColormap.from_list("bo", [V.SERIES[0], "#f2f2f2", V.SERIES[1]])


def _save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)


def factor_growth(fac: pd.DataFrame, oos_start: str) -> None:
    """Growth of $1 invested in each factor's long-short (or excess) return, log scale."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    idx = fac.index.to_timestamp()
    for i, c in enumerate(["RM-RF", "SMB", "HML"]):
        g = (1 + fac[c] / 100).cumprod()
        ax.plot(idx, g.values, color=V.SERIES[i], lw=1.6)
        ax.annotate(c, (idx[-1], g.values[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    color=V.INK, fontsize=9)
    cut = pd.Period(oos_start, "M").to_timestamp()
    ax.axvline(cut, color=V.NEUTRAL, lw=1, ls="--")
    ax.annotate("after the paper", (cut, 0.98), xycoords=("data", "axes fraction"), xytext=(5, -2),
                textcoords="offset points", va="top", color=V.INK_2, fontsize=8.5)
    ax.annotate("the paper's sample", (idx[0], 0.98), xycoords=("data", "axes fraction"), xytext=(5, -2),
                textcoords="offset points", va="top", color=V.INK_2, fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylabel("value of $1, log scale")
    ax.set_title(f"Growth of $1 in each factor, {fac.index[0]} to {fac.index[-1]}")
    ax.margins(x=0.06)
    _save(fig, "fig1_factor_growth.png")


def slopes_vs_paper(reg: dict, tg: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, s, lab in zip(axes, ["b", "s", "h"], ["market slope b", "size slope s", "value slope h"]):
        p = np.ravel(tg["table6"][s])
        m = np.ravel(reg["three_factor"][s])
        lo, hi = min(p.min(), m.min()) - 0.08, max(p.max(), m.max()) + 0.08
        ax.plot([lo, hi], [lo, hi], color=V.NEUTRAL, lw=1, ls="--")
        ax.scatter(p, m, s=28, color=V.SERIES[0], edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("paper (Table 6)")
        ax.set_title(lab)
    axes[0].set_ylabel("mine")
    fig.suptitle("Three-factor slopes for the 25 portfolios, mine against the paper's, 1963-1991",
                 color=V.INK, fontsize=11, fontweight="semibold", y=1.02)
    _save(fig, "fig2_slopes_vs_paper.png")


def intercept_maps(panels: list[tuple[str, list]], name: str, title: str, vmax: float = 0.6) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2))
    axes = np.atleast_1d(axes)
    for ax, (lab, a) in zip(axes, panels):
        a = np.asarray(a).reshape(5, 5)
        im = ax.imshow(a, cmap=DIVERGING, vmin=-vmax, vmax=vmax)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{a[i, j]:+.2f}", ha="center", va="center", fontsize=8.5, color=V.INK)
        ax.set_xticks(range(5), BM)
        ax.set_yticks(range(5), SIZE)
        ax.set_xlabel("book-to-market quintile")
        ax.set_title(lab)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("size quintile")
    cb = fig.colorbar(im, ax=list(axes), shrink=0.8)
    cb.set_label("intercept, % per month", color=V.INK_2)
    cb.outline.set_visible(False)
    fig.suptitle(title, color=V.INK, fontsize=11, fontweight="semibold")
    _save(fig, name)


def r2_by_model(reg: dict, tg: dict) -> None:
    from .replicate import MODEL_LABEL, PAPER_TABLE
    names = list(PAPER_TABLE)
    mine = [reg[n]["mean_R2"] for n in names]
    paper = [float(np.mean(tg[PAPER_TABLE[n]]["R2"])) for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, paper, w, color=V.NEUTRAL, label="paper")
    b2 = ax.bar(x + w / 2 + 0.01, mine, w, color=V.SERIES[0], label="mine")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"{r.get_height():.2f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=V.INK)
    ax.set_xticks(x, [MODEL_LABEL[n] for n in names])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("average adjusted R², 25 portfolios")
    ax.set_title("How much of the monthly variation each model explains, 1963-1991")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    _save(fig, "fig3_r2_by_model.png")


def ep_intercepts(t11: dict, tg: dict, labels: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    x = np.arange(len(labels))
    w = 0.36
    for ax, (k, lab) in zip(axes, [("capm_a", "Market only (CAPM)"), ("ff3_a", "Three-factor")]):
        ax.bar(x - w / 2 - 0.01, tg["table11"]["ep"][k], w, color=V.NEUTRAL, label="paper")
        ax.bar(x + w / 2 + 0.01, t11["ep"][k], w, color=V.SERIES[0], label="mine")
        ax.axhline(0, color=V.INK_2, lw=0.8)
        ax.set_xticks(x, labels)
        ax.set_xlabel("portfolio formed on E/P")
        ax.set_title(lab)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("intercept, % per month")
    axes[1].legend(loc="upper left")
    fig.suptitle("Intercepts for portfolios sorted on earnings/price, 1963-1991", color=V.INK, fontsize=11,
                 fontweight="semibold", y=1.02)
    _save(fig, "fig4_ep_intercepts.png")


def january(t10_paper_period: dict, t10_oos: dict, tg: dict, labels: tuple[str, str]) -> None:
    names = ["RM-RF", "SMB", "HML"]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sets = [("paper, 1963-1991", [tg["table10"]["factors"][n]["b"] for n in names], V.NEUTRAL),
            (f"mine, {labels[0]}", [t10_paper_period["factors"][n]["b"] for n in names], V.SERIES[0]),
            (f"mine, {labels[1]}", [t10_oos["factors"][n]["b"] for n in names], V.SERIES[1])]
    for i, (lab, vals, col) in enumerate(sets):
        bars = ax.bar(x + (i - 1) * (w + 0.02), vals, w, color=col, label=lab)
        for r in bars:
            h = r.get_height()
            ax.annotate(f"{h:.2f}", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3 if h >= 0 else -11),
                        textcoords="offset points", ha="center", fontsize=8, color=V.INK)
    ax.axhline(0, color=V.INK_2, lw=0.8)
    ax.set_xticks(x, names)
    ax.set_ylabel("extra return in January, % per month")
    ax.set_title("The January dummy b in R = a + b JAN + e")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    _save(fig, "fig5_january.png")


def premia_by_period(p: dict, o: dict, labels: tuple[str, str]) -> None:
    names = ["RM-RF", "SMB", "HML"]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (d, lab, col) in enumerate([(p, labels[0], V.SERIES[0]), (o, labels[1], V.SERIES[1])]):
        vals = [d["table2"]["explanatory"][n]["mean"] for n in names]
        ts = [d["table2"]["explanatory"][n]["t"] for n in names]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=col, label=lab)
        for r, t in zip(bars, ts):
            h = r.get_height()
            ax.annotate(f"{h:.2f} (t {t:.1f})", (r.get_x() + r.get_width() / 2, h),
                        xytext=(0, 3 if h >= 0 else -11), textcoords="offset points", ha="center", fontsize=8,
                        color=V.INK)
    ax.axhline(0, color=V.INK_2, lw=0.8)
    ax.set_xticks(x, names)
    ax.set_ylabel("average return, % per month")
    ax.set_title("Factor premiums in the paper's sample and after it")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    _save(fig, "fig6_premia_by_period.png")
