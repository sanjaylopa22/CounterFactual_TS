#!/usr/bin/env python
"""Paper figures from the per-seed metrics.

    python make_figures.py --out ./out [--figdir ./figures] [--pdf]

fig_tradeoff.png : per dataset, edit size (x, log) vs validity on held-out models (y); mean +- sd over seeds.
                   Better = up and to the left.
fig_sparsity.png : per dataset, share of input steps that are edited (lower = more compact edits).
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="./out")
ap.add_argument("--figdir", default="./figures")
ap.add_argument("--pdf", action="store_true", help="also write PDF copies")
a = ap.parse_args()
os.makedirs(a.figdir, exist_ok=True)
df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(a.out, "*", "seed*", "metrics.csv"))])

ORDER = ["basenn", "baseshift", "forecastcf", "forecastcf_m", "forecastcf_ens", "qp1", "qp3"]
LABEL = {"basenn": "BaseNN", "baseshift": "BaseShift", "forecastcf": "ForecastCF", "forecastcf_m": "ForecastCF + margin",
         "forecastcf_ens": "ForecastCF, 3 models", "qp1": "QP, 1 model (ours)", "qp3": "QP, 3 models (ours)"}
STYLE = {  # colour + marker + fill: the proposed methods are saturated, the comparators grey with distinct markers
    "basenn": ("#7a7a7a", "s", True), "baseshift": ("#7a7a7a", "^", True), "forecastcf": ("#4a4a4a", "o", True),
    "forecastcf_m": ("#4a4a4a", "o", False), "forecastcf_ens": ("#4a4a4a", "D", True),
    "qp1": ("#d55e00", "o", True), "qp3": ("#0072b2", "D", True)}
methods = [m for m in ORDER if m in set(df.method)]
datasets = sorted(df.dataset.unique())
mean, sd = df.groupby(["dataset", "method"]).mean(numeric_only=True), df.groupby(["dataset", "method"]).std(numeric_only=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def save(fig, name):
    p = os.path.join(a.figdir, name)
    fig.savefig(p, bbox_inches="tight")
    if a.pdf:
        fig.savefig(p.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def grid(n):
    ncol = min(4, n + 1)
    nrow = -(-(n + 1) // ncol)  # one extra cell for the legend
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, 2.1 * nrow + 0.3), squeeze=False)
    return fig, axs.ravel(), ncol


# ---- Figure 1: trade-off between edit size and cross-model validity
fig, axs, ncol = grid(len(datasets))
for ax, ds in zip(axs, datasets):
    for m in methods:
        if (ds, m) not in mean.index:
            continue
        c, mk, filled = STYLE[m]
        ax.errorbar(mean.loc[(ds, m), "prox_l1"], mean.loc[(ds, m), "validity_held"],
                    xerr=sd.loc[(ds, m), "prox_l1"], yerr=sd.loc[(ds, m), "validity_held"], fmt=mk, color=c, ms=5,
                    mfc=c if filled else "white", mew=1.2, elinewidth=0.8, capsize=0)
    xs = [mean.loc[(ds, m), "prox_l1"] for m in methods if (ds, m) in mean.index]
    if max(xs) / max(min(xs), 1e-9) > 6:  # wide range: log axis with readable ticks; narrow range: linear axis
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.margins(x=0.12)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(ds, loc="left")
    ax.set_xlabel("mean edit size (L1, scaled)")
    ax.set_ylabel("valid on held-out models")
for ax in axs[len(datasets):]:
    ax.axis("off")
handles = [plt.Line2D([], [], marker=STYLE[m][1], ls="", color=STYLE[m][0], ms=5, mew=1.2,
                      mfc=STYLE[m][0] if STYLE[m][2] else "white", label=LABEL[m]) for m in methods]
axs[len(datasets)].legend(handles=handles, loc="center left", frameon=False, title="up and to the left = better",
                          title_fontsize=7)
fig.tight_layout()
save(fig, "fig_tradeoff.png")

# ---- Figure 2: sparsity of the edits
fig, axs, ncol = grid(len(datasets))
for k, (ax, ds) in enumerate(zip(axs, datasets)):
    ms = [m for m in methods if (ds, m) in mean.index]
    ax.barh(range(len(ms)), [mean.loc[(ds, m), "sparsity"] for m in ms],
            xerr=[sd.loc[(ds, m), "sparsity"] for m in ms], color=[STYLE[m][0] for m in ms], error_kw=dict(lw=0.8),
            hatch=None)
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels([LABEL[m].replace(" (ours)", "*") for m in ms] if k % ncol == 0 else [""] * len(ms))
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_title(ds, loc="left")
    ax.set_xlabel("share of steps edited")
for ax in axs[len(datasets):]:
    ax.axis("off")
fig.tight_layout()
save(fig, "fig_sparsity.png")
print("* = proposed method. Caption: mean +- sd over seeds; lower share = more compact edits.")
