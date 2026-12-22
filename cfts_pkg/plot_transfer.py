#!/usr/bin/env python
"""Cross-architecture transfer: does a counterfactual that is valid on the optimised models stay valid on other
architectures (PatchTST, TiDE, TSMixer, TFT, DoFlow) that NO method used?   Needs a run made with --extra-archs.

    python plot_transfer.py --out ./out_arch [--figdir ./figures] [--pdf]

fig_transfer.png : rows = datasets, columns = held-out architectures; cell = validity (mean over seeds, printed).
                   top row: methods that optimise on 3 models (ForecastCF 3 models, QP 3 models) and their difference;
                   bottom row: single-model methods (ForecastCF + margin, QP 1 model) and their difference.
                   "3 base models" = the three held-out GRU/MLP/DLinear models of the main experiment.
transfer.csv     : the numbers behind the figure.
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="./out_arch")
ap.add_argument("--figdir", default="./figures")
ap.add_argument("--pdf", action="store_true")
a = ap.parse_args()
os.makedirs(a.figdir, exist_ok=True)
df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(a.out, "*", "seed*", "metrics.csv"))])
xcols = [c for c in df.columns if c.startswith("xvalid_")]
if not xcols:
    raise SystemExit("no xvalid_* columns: run run_experiment.py with --extra-archs first")
NAMES = {"validity_held": "3 base\nmodels", "xvalid_patchtst": "PatchTST", "xvalid_tide": "TiDE",
         "xvalid_tsmixer": "TSMixer", "xvalid_tft": "TFT", "xvalid_doflow": "DoFlow"}
cols = ["validity_held"] + xcols
mean = df.groupby(["dataset", "method"])[cols].mean()
mean.to_csv(os.path.join(a.figdir, "transfer.csv"))
datasets = sorted(df.dataset.unique())
LAB = {"forecastcf_ens": "ForecastCF, 3 models", "qp3": "QP, 3 models (ours)", "forecastcf_m": "ForecastCF + margin",
       "qp1": "QP, 1 model (ours)"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "xtick.labelsize": 6.5, "ytick.labelsize": 7, "savefig.dpi": 300})


def table(m):
    return np.array([[mean.loc[(d, m), c] if (d, m) in mean.index else np.nan for c in cols] for d in datasets])


def panel(ax, M, title, cmap, vmin, vmax, ylabels, fmt="{:.2f}"):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), [NAMES.get(c, c) for c in cols], rotation=40, ha="right")
    ax.set_yticks(range(len(datasets)), datasets if ylabels else [""] * len(datasets))
    ax.set_title(title, loc="left")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                v = (M[i, j] - vmin) / (vmax - vmin)
                ax.text(j, i, fmt.format(M[i, j]).replace("0.", ".", 1) if abs(M[i, j]) < 1 else fmt.format(M[i, j]),
                        ha="center", va="center", fontsize=6, color="white" if v < 0.3 or v > 0.75 else "black")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


fig, axs = plt.subplots(2, 3, figsize=(7.2, 2 * (0.3 * len(datasets) + 1.7) + 1.4), squeeze=False,
                        gridspec_kw=dict(hspace=0.9, wspace=0.4))
for r, (b, o) in enumerate([("forecastcf_ens", "qp3"), ("forecastcf_m", "qp1")]):
    A, B = table(b), table(o)
    panel(axs[r, 0], A, LAB[b], "viridis", 0, 1, True)
    im = panel(axs[r, 1], B, LAB[o], "viridis", 0, 1, False)
    lim = max(0.2, float(np.nanmax(np.abs(B - A))))
    imd = panel(axs[r, 2], B - A, "difference (QP - ForecastCF)", "RdBu", -lim, lim, False, "{:+.2f}")
    if r == 0:
        fig.colorbar(im, ax=axs[r, :2], shrink=0.8, pad=0.02, label="valid at every step")
    fig.colorbar(imd, ax=axs[r, 2], shrink=0.8, pad=0.02, label="difference (0 = equal)")
p = os.path.join(a.figdir, "fig_transfer.png")
fig.savefig(p, bbox_inches="tight")
if a.pdf:
    fig.savefig(p.replace(".png", ".pdf"), bbox_inches="tight")
plt.close(fig)
print("wrote", p, "and transfer.csv")
print(mean.round(3).to_string())
