#!/usr/bin/env python
"""Paired comparison across seeds (same seed = same data subsample, same models, same explained windows).

    python compare.py --out ./out            -> out/compare.csv and out/compare.md

For each dataset and each pair (A vs B) and metric it reports the mean difference A-B over seeds, its sd,
the number of seeds in which A is better, and n seeds. With 5 seeds the smallest exact sign-test p-value is 0.0625,
so read the counts ("5/5 seeds"), do not rely on p-values.
"""
import argparse
import glob
import math
import os

import pandas as pd

PAIRS = [("qp1", "forecastcf"), ("qp1", "forecastcf_m"), ("qp3", "forecastcf_ens"), ("qp3", "qp1"),
         ("forecastcf_ens", "forecastcf_m")]
# (metric, higher_is_better)
METRICS = [("validity_held", True), ("validity_opt", True), ("prox_l1", False), ("sparsity", False),
           ("smoothness", False), ("plaus_ratio", False)]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="./out")
a = ap.parse_args()
df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(a.out, "*", "seed*", "metrics.csv"))])
METRICS += [(c, True) for c in df.columns if c.startswith("xvalid_") or c == "validity_held_all"]


def sign_p(k, n):  # two-sided exact sign test
    if n == 0:
        return float("nan")
    k = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


rows = []
for ds, g in df.groupby("dataset"):
    for A, B in PAIRS:
        ga, gb = g[g.method == A].set_index("seed"), g[g.method == B].set_index("seed")
        seeds = ga.index.intersection(gb.index)
        if len(seeds) == 0:
            continue
        for m, hib in METRICS:
            d = (ga.loc[seeds, m] - gb.loc[seeds, m]).dropna()
            if d.empty:
                continue
            better = int(((d > 0) if hib else (d < 0)).sum())
            ties = int((d == 0).sum())
            rows.append(dict(dataset=ds, A=A, B=B, metric=m, n_seeds=len(d), mean_diff=d.mean(),
                             sd_diff=d.std() if len(d) > 1 else float("nan"), A_better=f"{better}/{len(d)}",
                             sign_p=sign_p(better, len(d) - ties) if len(d) > 1 else float("nan")))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(a.out, "compare.csv"), index=False)
pretty = res.copy()
for c in ("mean_diff", "sd_diff", "sign_p"):
    pretty[c] = pretty[c].map(lambda v: f"{v:.3f}")
with open(os.path.join(a.out, "compare.md"), "w") as fh:
    fh.write(pretty.to_markdown(index=False))
print(pretty.to_string(index=False))
