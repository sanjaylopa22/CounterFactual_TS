#!/usr/bin/env python
"""Introduction figure from OUR results: one explained window, three panels.

  (a) the input window and the counterfactual inputs of each method (the edits),
  (b) the forecast of the explained model against the target band,
  (c) the forecast of a model that no method used (same architecture, other seed) against the same band.
  A cross marks every forecast step that lies outside the band.

Needs a run that stored the forecasts (they are not stored by default):

    python run_experiment.py --dataset tourism --data-root ./data --out ./out_intro --seeds 0 \
        --methods forecastcf,qp1,qp3 --save-forecasts
    python plot_intro.py --out ./out_intro --dataset tourism --seed 0 [--window 0] [--heldout 3]

The window is the `--window`-th (default first) explained window that ALL chosen methods solved; it is not chosen by
how good it looks. Model indices: 0 explained (gru_s0), 1 mlp_s0, 2 dlinear_s0, 3 gru_s1, 4 mlp_s1, 5 dlinear_s1.
Writes ./figures/fig_intro_<dataset>_seed<seed>.pdf (and .png with --png).
"""
import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--methods", default="forecastcf,qp1,qp3")
ap.add_argument("--window", type=int, default=0, help="index among the windows solved by all methods")
ap.add_argument("--heldout", type=int, default=3, help="model index shown in panel (c); 3 = gru_s1")
ap.add_argument("--figdir", default="./figures")
ap.add_argument("--png", action="store_true")
a = ap.parse_args()
methods = a.methods.split(",")
D = {m: np.load(os.path.join(a.out, a.dataset, f"seed{a.seed}", f"cf_{m}.npz"), allow_pickle=False) for m in methods}
for m in methods:
    if "F_orig" not in D[m].files:
        raise SystemExit(f"cf_{m}.npz has no forecasts: re-run run_experiment.py with --save-forecasts")
ok = np.all([D[m]["found"] for m in methods], axis=0)
pick = np.flatnonzero(ok)
if len(pick) <= a.window:
    raise SystemExit(f"only {len(pick)} windows were solved by all methods")
i = int(pick[a.window])
ref = D[methods[0]]
x, L, U = ref["X"][i], ref["L"][i], ref["U"][i]
back, h = len(x), len(L)

NAME = {"forecastcf": "ForecastCF", "forecastcf_m": "ForecastCF+margin", "forecastcf_ens": "ForecastCF-3",
        "qp1": "QP-1 (ours)", "qp3": "QP-3 (ours)"}
COL = {"forecastcf": "#4a4a4a", "forecastcf_m": "#4a4a4a", "forecastcf_ens": "#7a7a7a", "qp1": "#d55e00", "qp3": "#0072b2"}
LS = {"forecastcf": "--", "forecastcf_m": "--", "forecastcf_ens": ":", "qp1": "-", "qp3": "-"}

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 400})
fig, axs = plt.subplots(1, 3, figsize=(4.8, 2.0))
t_in = np.arange(-back, 0)
t_f = np.arange(1, h + 1)

axs[0].plot(t_in, x, color="black", lw=1.4, label="input")
for m in methods:
    axs[0].plot(t_in, D[m]["cf"][i], color=COL[m], ls=LS[m], lw=1.1, label=NAME[m])
axs[0].set_title("(a) input and edits", loc="left")
axs[0].set_xlabel("steps before forecast origin")
axs[0].set_ylabel("value (scaled)")

for ax, k, ttl in ((axs[1], 0, "(b) explained model"), (axs[2], a.heldout, "(c) held-out model")):
    ax.fill_between(t_f, L, U, color="#cfe8cf", lw=0, label="target band")
    ax.plot(t_f, L, color="#5a9a5a", lw=0.6)
    ax.plot(t_f, U, color="#5a9a5a", lw=0.6)
    ax.plot(t_f, ref["F_orig"][k, i], color="black", lw=1.4, label="forecast of input")
    for m in methods:
        f = D[m]["F_cf"][k, i]
        ax.plot(t_f, f, color=COL[m], ls=LS[m], lw=1.1)
        out = (f < L - 1e-9) | (f > U + 1e-9)  # forecast steps outside the band
        ax.plot(t_f[out], f[out], ls="", marker="x", ms=3.5, mew=0.9, color=COL[m])
    ax.set_title(ttl, loc="left")
    ax.set_xlabel("steps ahead")
h0, l0 = axs[0].get_legend_handles_labels()
h1, l1 = axs[1].get_legend_handles_labels()
from matplotlib.lines import Line2D  # noqa: E402
h1.append(Line2D([], [], ls='', marker='x', ms=3.5, mew=0.9, color='#4a4a4a')); l1.append('step outside band')
fig.legend(h0 + h1, l0 + l1, loc="upper center", ncol=len(h0 + h1), frameon=False, bbox_to_anchor=(0.5, 1.07),
           columnspacing=0.8, handlelength=1.4, fontsize=6.5)
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8)
os.makedirs(a.figdir, exist_ok=True)
base = os.path.join(a.figdir, f"fig_intro_{a.dataset}_seed{a.seed}")
fig.savefig(base + ".pdf", bbox_inches="tight")
if a.png:
    fig.savefig(base + ".png", bbox_inches="tight")
print("wrote", base + ".pdf", f"(window {int(ref['idx'][i])} of the test set; edit L1 per step:",
      {m: round(float(np.abs(D[m]['cf'][i] - x).mean()), 3) for m in methods}, ")")
