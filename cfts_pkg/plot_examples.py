#!/usr/bin/env python
"""Qualitative figure: the original input window and the edit each method makes (scaled units).

    python plot_examples.py --out ./out --dataset nn5 --seed 0 --k 3 [--methods forecastcf,qp1,qp3]

Picks the first k explained windows that ALL chosen methods solved, so the panels are comparable.
"""
import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="./out")
ap.add_argument("--dataset", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--methods", default="forecastcf,qp1,qp3")
ap.add_argument("--figdir", default="./figures")
a = ap.parse_args()
methods = a.methods.split(",")
D = {m: np.load(os.path.join(a.out, a.dataset, f"seed{a.seed}", f"cf_{m}.npz"), allow_pickle=False) for m in methods}
ok = np.all([D[m]["found"] for m in methods], axis=0)
pick = np.flatnonzero(ok)[:a.k]
if len(pick) == 0:
    raise SystemExit("no window was solved by all chosen methods")
COL = {"forecastcf": "#4a4a4a", "forecastcf_m": "#4a4a4a", "forecastcf_ens": "#4a4a4a", "basenn": "#7a7a7a",
       "baseshift": "#7a7a7a", "qp1": "#d55e00", "qp3": "#0072b2"}
LS = {"forecastcf": "--", "forecastcf_m": "--", "forecastcf_ens": ":", "basenn": "-.", "baseshift": "-.", "qp1": "-", "qp3": "-"}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
fig, axs = plt.subplots(2, len(pick), figsize=(7.2, 3.6), squeeze=False, sharex="col")
for j, i in enumerate(pick):
    x = D[methods[0]]["X"][i]
    t = np.arange(-len(x), 0)
    axs[0, j].plot(t, x, color="black", lw=1.4, label="original input")
    for m in methods:
        axs[0, j].plot(t, D[m]["cf"][i], color=COL[m], ls=LS[m], lw=1.1, label=m)
        axs[1, j].plot(t, D[m]["cf"][i] - x, color=COL[m], ls=LS[m], lw=1.1)
    axs[0, j].set_title(f"window {int(D[methods[0]]['idx'][i])}", loc="left")
    axs[1, j].axhline(0, color="#999999", lw=0.6)
    axs[1, j].set_xlabel("steps before forecast origin")
axs[0, 0].set_ylabel("input (scaled)")
axs[1, 0].set_ylabel("edit = counterfactual - input")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.95))
os.makedirs(a.figdir, exist_ok=True)
p = os.path.join(a.figdir, f"fig_examples_{a.dataset}_seed{a.seed}.png")
fig.savefig(p, bbox_inches="tight")
print("wrote", p)
