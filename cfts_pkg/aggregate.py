#!/usr/bin/env python
"""Collect out/<dataset>/seed*/metrics.csv -> summary.csv (mean +- std over seeds) and summary.md / summary.tex.

    python aggregate.py --out ./out
"""
import argparse
import glob
import os

import pandas as pd

COLS = ["validity_opt", "validity_held", "stepval_held", "prox_l1", "sparsity", "smoothness", "plaus_ratio",
        "runtime_ms", "unreachable"]
ORDER = ["basenn", "baseshift", "forecastcf", "forecastcf_m", "forecastcf_ens", "qp1", "qp3"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="./out")
a = ap.parse_args()
frames = [pd.read_csv(f) for f in glob.glob(os.path.join(a.out, "*", "seed*", "metrics.csv"))]
if not frames:
    raise SystemExit("no metrics.csv found under " + a.out)
df = pd.concat(frames)
COLS = COLS + [c for c in df.columns if c.startswith("xvalid_") or c == "validity_held_all"]
g = df.groupby(["dataset", "method"])[COLS]
mean, std = g.mean(), g.std()
n = df.groupby(["dataset", "method"])["seed"].nunique().rename("seeds")
summ = mean.join(std, rsuffix="_std").join(n).reset_index()
summ["m"] = summ["method"].map({m: i for i, m in enumerate(ORDER)})
summ = summ.sort_values(["dataset", "m"]).drop(columns="m")
summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)

pretty = summ[["dataset", "method", "seeds"]].copy()
for c in COLS:
    pretty[c] = [f"{m:.3f}\u00b1{s:.3f}" if pd.notna(s) else f"{m:.3f}" for m, s in zip(summ[c], summ[c + "_std"])]
with open(os.path.join(a.out, "summary.md"), "w") as fh:
    fh.write(pretty.to_markdown(index=False))
with open(os.path.join(a.out, "summary.tex"), "w") as fh:
    fh.write(pretty.to_latex(index=False, escape=True))
print(pretty.to_string(index=False))
