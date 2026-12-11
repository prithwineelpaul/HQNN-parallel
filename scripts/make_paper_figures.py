"""Regenerate Figures 2 and 3 of the paper from the repository's per-run records.

    python make_figures.py <path/to/runs.csv> [output folder]

Figure 2 (fig2_forest.png): paired differences, control minus HQNN-Parallel, at 4,000 training images,
10 seeds, both protocols, three datasets. Figure 3 (fig3_scaling.png): the same differences against
training-set size, 5 seeds, early stopping (top) and the fixed 50-epoch budget (bottom).
Needs numpy, pandas, scipy and matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "runs.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "results" / "figures"
runs = pd.read_csv(RUNS)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})

MARG = {"mnist": 0.003, "fashion": 0.005, "cifar10": 0.01}       # equivalence margins (fraction)
DSN = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10"}
ORDER = ["hqnn_noent", "hqnn_frozen", "hqnn_smallinit", "cls_dense", "cls_sin", "cls_matched", "no_middle"]
YLAB = {"hqnn_noent": "PQC without CNOTs", "hqnn_frozen": "PQC, frozen random", "hqnn_smallinit": "PQC, small init",
        "cls_dense": "Dense + BN + ReLU", "cls_sin": "Dense + sin", "cls_matched": "Matched classical (180)",
        "no_middle": "No middle block"}


def t_ci(x, alpha=0.05):
    x = np.asarray(x, float)
    h = stats.t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def paired(df, ref="hqnn"):
    piv = df.pivot_table(index="seed", columns="model", values="test_acc")
    rows = []
    for m in [c for c in piv.columns if c != ref]:
        d = (piv[m] - piv[ref]).dropna().values * 100
        lo, hi = t_ci(d)
        rows.append(dict(model=m, mean=d.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows).set_index("model")


def sel(ds, n, prot, seeds):
    return runs[(runs.dataset == ds) & (runs.n_train == n) & (runs.protocol == prot) & runs.seed.isin(seeds)]


# ---------------- Figure 2
C_ES, C_FX = "#2a78d6", "#eb6834"
XL = {"mnist": 0.42, "fashion": 0.95, "cifar10": 2.0}
fig, axes = plt.subplots(1, 3, figsize=(6.15, 2.75), sharey=True, gridspec_kw=dict(wspace=0.12))
y = np.arange(len(ORDER))[::-1]
for ax, ds in zip(axes, MARG):
    m = MARG[ds] * 100
    ax.axvspan(-m, m, color="#ecebe6", zorder=0, lw=0)
    ax.axvline(0, color="#8a8f98", lw=0.7, zorder=1)
    for prot, col, mk, off in [("es", C_ES, "o", 0.16), ("fixed", C_FX, "s", -0.16)]:
        t = paired(sel(ds, 4000, prot, range(10))).loc[ORDER]
        ax.errorbar(t["mean"], y + off, xerr=[t["mean"] - t["lo"], t["hi"] - t["mean"]], fmt=mk, color=col,
                    ms=4, lw=1.1, capsize=0, zorder=3)
    ax.set_xlim(-XL[ds], XL[ds])
    ax.set_title(f"{DSN[ds]} (±{m:g} pp)")
    ax.axhline(3.5, color="#d9d8d3", lw=0.6)
    ax.axhline(0.5, color="#d9d8d3", lw=0.6)
axes[0].set_yticks(y)
axes[0].set_yticklabels([YLAB[k] for k in ORDER])
axes[0].set_ylim(-0.6, len(ORDER) - 0.4)
axes[1].set_xlabel("Control − HQNN-Parallel, test accuracy (pp)")
axes[0].legend(handles=[Line2D([], [], color=C_ES, marker="o", lw=1.1, ms=4, label="early stopping"),
                        Line2D([], [], color=C_FX, marker="s", lw=1.1, ms=4, label="fixed 50-epoch budget")],
               loc="upper left", bbox_to_anchor=(-0.05, -0.2), ncol=2, handlelength=1.6)
axes[2].text(1.0, -0.245, "→ control better", transform=axes[2].transAxes, ha="right", va="top", fontsize=8,
             color="#5f5f5a")
fig.savefig(OUT / "fig2_forest.png")
plt.close(fig)

# ---------------- Figure 3
CTRL = ["hqnn_noent", "no_middle", "cls_dense", "cls_matched"]
CL = {"hqnn_noent": "#2a78d6", "no_middle": "#1baf7a", "cls_dense": "#eb6834", "cls_matched": "#6250d6"}
CLAB = {"hqnn_noent": "PQC without CNOTs", "no_middle": "No middle block", "cls_dense": "Dense + BN + ReLU",
        "cls_matched": "Matched classical (180)"}
DODGE = dict(zip(CTRL, [0.9, 0.965, 1.035, 1.1]))
SCAL = ["hqnn"] + CTRL


def diffs(ds, prot):
    d = runs[(runs.dataset == ds) & (runs.protocol == prot) & runs.model.isin(SCAL) & (runs.seed < 5)]
    out = []
    for n, g in d.groupby("n_train"):
        t = paired(g)
        for m in CTRL:
            out.append(dict(n=n, model=m, mean=t.loc[m, "mean"], lo=t.loc[m, "lo"], hi=t.loc[m, "hi"]))
    return pd.DataFrame(out)


def ktick(v):
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


fig, axes = plt.subplots(2, 3, figsize=(6.15, 4.3), gridspec_kw=dict(wspace=0.32, hspace=0.42))
for j, ds in enumerate(MARG):
    for i, p in enumerate(("es", "fixed")):
        ax, m, d = axes[i, j], MARG[ds] * 100, diffs(ds, p)
        ax.axhspan(-m, m, color="#ecebe6", lw=0, zorder=0)
        ax.axhline(0, color="#8a8f98", lw=0.7, zorder=1)
        for c in CTRL:
            s = d[d.model == c].sort_values("n")
            ax.errorbar(s.n * DODGE[c], s["mean"], yerr=[s["mean"] - s.lo, s.hi - s["mean"]], fmt="o-", ms=3, lw=0.9,
                        elinewidth=0.8, capsize=0, color=CL[c], zorder=3, label=CLAB[c])
        ax.set_xscale("log")
        ax.minorticks_off()
        ns = sorted(d.n.unique())
        show = ns if p == "fixed" else [v for v in ns if v in (500, 2000, 8000) or v == ns[-1]]
        ax.set_xticks(ns)
        ax.set_xticklabels([ktick(v) if v in show else "" for v in ns])
        ax.set_xlim(ns[0] * 0.8, ns[-1] * 1.25)
        lo, hi = min(d.lo.min(), -m), max(d.hi.max(), m)
        ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
        if i == 0:
            ax.set_title(f"{DSN[ds]} (±{m:g} pp)")
        if j == 0:
            ax.set_ylabel(("Early stopping" if p == "es" else "Fixed 50 epochs") + "\ncontrol − HQNN (pp)")
axes[1, 1].set_xlabel("Training images (log scale)")
axes[1, 0].legend(loc="upper left", bbox_to_anchor=(-0.32, -0.36), ncol=4, handlelength=1.4, columnspacing=1.0)
fig.savefig(OUT / "fig3_scaling.png")
plt.close(fig)
print("wrote", OUT / "fig2_forest.png", "and", OUT / "fig3_scaling.png")
