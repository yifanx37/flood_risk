"""Matplotlib charts for the deck. Palette validated with the dataviz checker:
three fixed-order series; aqua is low-contrast, so every chart pairs marker
shape (circle / square / diamond) with colour, and every slide carries a table."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
LOSS, FREQ, SEV = "#2a78d6", "#eb6834", "#1baf7a"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def ae_dot_chart(df: pd.DataFrame, path, title: str = "", width: float = 7.2) -> None:
    """Horizontal dot plot: loss / frequency (with 95% CI) / severity A/E per level."""
    d = df[df["level"] != "TOTAL"].iloc[::-1].reset_index(drop=True)
    n = len(d)
    fig, ax = plt.subplots(figsize=(width, max(5.2, 0.3 * n + 1.4)))
    y = np.arange(n)
    ax.axvline(1.0, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(1.0, -0.75, " A/E = 1", color=INK_2, fontsize=8, va="center")

    f = d["ae_frequency"].to_numpy()
    lo = d["ae_frequency_lo95"].to_numpy(); hi = d["ae_frequency_hi95"].to_numpy()
    ok = np.isfinite(f)
    ax.hlines(y[ok] + 0.18, lo[ok], hi[ok], color=FREQ, lw=2, alpha=0.55, zorder=2)
    ax.scatter(f[ok], y[ok] + 0.18, marker="s", s=42, color=FREQ, edgecolor=SURFACE, lw=1.5,
               zorder=3, label="Frequency (95% CI)")
    s = d["ae_severity"].to_numpy()
    ok_s = np.isfinite(s)
    if ok_s.any():
        ax.scatter(s[ok_s], y[ok_s] - 0.18, marker="D", s=40, color=SEV, edgecolor=SURFACE, lw=1.5,
                   zorder=3, label="Severity")
    l = d["ae_loss"].to_numpy()
    ok_l = np.isfinite(l)
    ax.scatter(l[ok_l], y[ok_l], marker="o", s=70, color=LOSS, edgecolor=SURFACE, lw=2, zorder=4,
               label="Loss (PD×LGD×EAD)")
    for yi, li in zip(y[ok_l], l[ok_l]):
        ax.annotate(f"{li:.2f}", (li, yi), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)

    ax.set_yticks(y, d["level"].astype(str))
    ax.set_ylim(-1.1, n - 0.4)
    vals = np.concatenate([l[ok_l], f[ok], s[ok_s], hi[ok], [1.0]])
    vals = vals[np.isfinite(vals)]
    xmax = min(max(2.0, np.nanmax(vals) * 1.12), 6.0) if len(vals) else 2.0
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Actual / Expected")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    if title:
        ax.set_title(title, loc="left", fontsize=11, pad=26)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def calibration_chart(df: pd.DataFrame, path, width: float = 7.2) -> None:
    """Actual vs expected claim frequency by PD decile (one series, so no legend box)."""
    d = df[df["level"] != "TOTAL"].copy()
    d["k"] = pd.to_numeric(d["level"], errors="coerce")
    d = d[d["k"].notna() & (d["policy_years"] > 0)].sort_values("k")
    act = d["actual_claims"] / d["policy_years"] * 100
    exp = d["expected_claims"] / d["policy_years"] * 100
    fig, ax = plt.subplots(figsize=(width, 4.2))
    top = float(np.nanmax([act.max(), exp.max()])) * 1.1
    ax.plot([0, top], [0, top], color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.scatter(exp, act, s=60, color=LOSS, edgecolor=SURFACE, lw=2, zorder=3)
    for e, a, k in zip(exp, act, d["k"]):
        ax.annotate(f"D{int(k)}", (e, a), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlim(0, top); ax.set_ylim(0, top)
    ax.set_xlabel("Expected claims per 100 policy-years (PD)")
    ax.set_ylabel("Actual claims per 100 policy-years")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)
