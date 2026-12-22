#!/usr/bin/env python
"""Appendix: does the size of the explained forecaster matter?

    python run_size.py --dataset nn5 --data-root ./dataset --out ./out_size --seeds 0,1,2

Two sweeps (one factor at a time), each explaining a forecaster of a different size:
    GRU hidden size   --gru-hidden 8,16,32,64,128      (main runs: 32)
    MLP depth         --mlp-depth 1,2,3,4              (hidden 128; main runs: 2 hidden layers)
For a sweep over family F the explained model (index 0) and its held-out twin (same size, other seed) have the swept
size; the other two families keep the main-run size. Optimisation set of QP-3 / ForecastCF-3: the explained model plus
the two other families (seed 0). Held-out models: the twin and the other two families with seed 1. Everything else
(band, box, margin, lam, iterations, steps) is as in the main runs.
Methods: forecastcf (explained model), qp1 (explained model), qp3, forecastcf_ens.

Reported per setting (mean and sd over seeds): parameters, test MSE of the explained model, validity on the optimised and
the held-out models, edit size, share without a returned edit, run time per window and mean iterations.

Output: <out>/size.csv (raw), size_table.tex, fig_size.pdf
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch.nn as nn

from cfts import models as M
from cfts.methods import forecastcf, qp_counterfactual
from cfts.metrics import evaluate
from exp_common import common_args, fmt, instances, mean_sd, method_kwargs, prepare, train


class MLPDepth(nn.Module):
    """MLP with `depth` hidden ReLU layers (main runs: depth 2, hidden 128) and the residual on the last value."""

    def __init__(self, back, horizon, depth=2, hidden=128):
        super().__init__()
        layers, d = [], back
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, horizon))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x) + x[:, -1:]


def register(sweep, v):
    """Register a model kind for this setting in cfts.models.KINDS (train_forecaster looks kinds up there)."""
    if sweep == "gru_hidden":
        M.KINDS[f"gru_h{v}"] = lambda back, horizon, v=v: M.GRUF(back, horizon, hidden=v)
        return f"gru_h{v}", "gru"
    M.KINDS[f"mlp_d{v}"] = lambda back, horizon, v=v: MLPDepth(back, horizon, depth=v)
    return f"mlp_d{v}", "mlp"


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--gru-hidden", default="8,16,32,64,128")
    ap.add_argument("--mlp-depth", default="1,2,3,4")
    ap.set_defaults(n_eval=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "size.csv")
    if not a.report_only:
        kw = method_kwargs(a)
        settings = [("gru_hidden", int(v)) for v in a.gru_hidden.split(",") if v] + \
                   [("mlp_depth", int(v)) for v in a.mlp_depth.split(",") if v]
        rows = []
        for seed in [int(s) for s in a.seeds.split(",")]:
            P = prepare(a, seed)
            b = 1000 * seed
            for sweep, v in settings:
                kind, fam = register(sweep, v)
                others = [f for f in ("gru", "mlp", "dlinear") if f != fam]
                m0, mse0 = train(kind, P, b, a.epochs)
                twin, _ = train(kind, P, b + 500, a.epochs)
                comp = [train(f, P, b + 10 * (j + 1), a.epochs)[0] for j, f in enumerate(others)]
                hold = [train(f, P, b + 600 + 10 * (j + 1), a.epochs)[0] for j, f in enumerate(others)]
                models = [m0] + comp + [twin] + hold  # 0 explained | 1,2 companions | 3 twin | 4,5 others (fresh seed)
                X, Lq, Uq, ctx, _ = instances(m0, P, a, seed)
                print(f"[seed {seed}] {sweep}={v}: params={n_params(m0)} test_mse={mse0:.5f} explaining {len(X)}", flush=True)
                if len(X) == 0:
                    continue
                for name, fn, k2, opt in (("forecastcf", forecastcf, kw["cf"], [0]), ("qp1", qp_counterfactual, kw["qp"], [0]),
                                          ("forecastcf_ens", forecastcf, kw["cf"], [0, 1, 2]),
                                          ("qp3", qp_counterfactual, kw["qp"], [0, 1, 2])):
                    kk = dict(k2)
                    if name == "forecastcf":
                        kk["margin"] = 0.0  # ForecastCF as in the main table (no margin)
                    out = fn([models[i] for i in opt], X, Lq, Uq, ctx, **kk)
                    res = evaluate(out, X, Lq, Uq, models, opt, [3, 4, 5], ctx)
                    res.update(sweep=sweep, size=v, seed=seed, method=name, params=n_params(m0), test_mse=mse0)
                    rows.append(res)
                    print(f"    {name:15s} opt={res['validity_opt']:.3f} held={res['validity_held']:.3f} "
                          f"L1={res['prox_l1']:.4f} none={res['unreachable']:.3f} {res['runtime_ms']:.0f}ms", flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)
    report(a, path)


def report(a, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(path)
    cols = ["validity_opt", "validity_held", "prox_l1", "unreachable", "runtime_ms", "mean_iters", "params", "test_mse"]
    s = mean_sd(df, ["sweep", "size", "method"], cols)
    nm = {"forecastcf": "ForecastCF", "qp1": "QP-1", "forecastcf_ens": "ForecastCF-3", "qp3": "QP-3"}
    lab = {"gru_hidden": "GRU hidden", "mlp_depth": "MLP depth"}
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Size of the explained forecaster on " + a.dataset.upper().replace("_", r"\_") + r". Validity on the "
             r"optimised and on the held-out models, edit size $\ell_1$, share without a returned edit (``none'') and "
             r"run time per window, for QP-1 and QP-3 (ForecastCF-3 for reference). Mean over seeds.}",
             r"\label{tab:size}", r"\small", r"\begin{tabular}{llrrcccccc}", r"\toprule",
             r"Sweep & Size & Params & MSE & Method & opt. & held-out & $\ell_1$ & none & ms \\", r"\midrule"]
    for sweep in ("gru_hidden", "mlp_depth"):
        for size in sorted(s[s["sweep"] == sweep]["size"].unique()):
            for k, meth in enumerate(("qp1", "qp3", "forecastcf_ens")):
                r = s[(s["sweep"] == sweep) & (s["size"] == size) & (s["method"] == meth)]
                if r.empty:
                    continue
                r = r.iloc[0]
                first_size = size == sorted(s[s["sweep"] == sweep]["size"].unique())[0]
                if k == 0:
                    head = (f"{lab[sweep] if first_size else ''} & {int(size)} & {int(r['params'])} & "
                            f"{r['test_mse']:.4f}")
                else:
                    head = " & & & "
                lines.append(f"{head} & {nm[meth]} & {r['validity_opt']:.2f} & {r['validity_held']:.2f} & "
                             f"{fmt(r['prox_l1'], None, 3)} & {r['unreachable']:.2f} & {r['runtime_ms']:.0f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(a.out, "size_table.tex"), "w").write("\n".join(lines) + "\n")

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.8), sharex="col")
    sty = {"qp1": ("tab:orange", "^", "-"), "qp3": ("tab:blue", "s", "-"), "forecastcf_ens": ("0.3", "s", ":"),
           "forecastcf": ("0.55", "o", "--")}
    for r_, sweep in enumerate(("gru_hidden", "mlp_depth")):
        for c_, (col, yl) in enumerate((("validity_held", "held-out validity"), ("prox_l1", r"edit size $\ell_1$"),
                                        ("runtime_ms", "ms per window"))):
            ax = axes[r_, c_]
            for meth, (c, mk, ls) in sty.items():
                g = s[(s["sweep"] == sweep) & (s["method"] == meth)].sort_values("size")
                if g.empty:
                    continue
                ax.errorbar(g["size"], g[col], yerr=g[col + "_sd"].fillna(0), color=c, marker=mk, ms=3.5, ls=ls, lw=1.2,
                            capsize=1.5, label=nm[meth])
            if sweep == "gru_hidden":
                ax.set_xscale("log", base=2)
            if col == "runtime_ms":
                ax.set_yscale("log")
            ax.set_xlabel(lab[sweep] + (" size" if sweep == "gru_hidden" else " (layers)"), fontsize=7)
            ax.set_ylabel(yl, fontsize=7)
            ax.tick_params(labelsize=6)
            ax.grid(True, ls=":", alpha=0.5)
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_size.pdf"))
    print(f"wrote {a.out}/size_table.tex and fig_size.pdf")


if __name__ == "__main__":
    main()
