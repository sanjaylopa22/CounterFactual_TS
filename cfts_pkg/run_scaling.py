#!/usr/bin/env python
"""Appendix: how the run time scales with window length L, horizon H and number of jointly constrained models K.

    python run_scaling.py --dataset nn5 --data-root ./dataset --out ./out_scaling --seeds 0,1,2

Three one-factor sweeps around the dataset defaults (the other two factors stay at their default):
    L (input length)    --backs 30,60,120,240
    H (horizon)         --horizons 12,24,56,96
    K (models)          --ks 1,3,5,7        K=1 is QP-1 / ForecastCF-M, K=3 is QP-3 / ForecastCF-3 (default models)
For L and H both K=1 and K=3 are run. Methods timed: qp (K models) and forecastcf (K models, same margin).
Per setting it records: QP size (variables = L, constraint rows = 2*K*H + 2*L), run time per explained window,
mean iterations, found rate, and the cost of one Jacobian per model (the part of an iteration that is not the solver).

Caveat: a run time is only comparable between settings with a similar found rate: windows the QP declares
infeasible leave after the first solve, so a low "found" makes the QP look faster. The table prints the found rate.

Models are trained once per (L,H) setting and seed and shared by all K (pool order: gru_s0, mlp_s0, dlinear_s0,
gru_s1, mlp_s1, dlinear_s1, gru_s2; the first K are optimised). Run times are CPU wall time on this machine
(torch uses 2 threads); only ratios between settings are meant to be compared.

Output: <out>/scaling.csv (raw), scaling_table.tex, fig_scaling.pdf
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from exp_common import common_args, fmt, instances, method_kwargs, mean_sd, prepare, train
from cfts.methods import forecastcf, qp_counterfactual
from cfts.models import jacobian

POOL = [("gru", 0), ("mlp", 0), ("dlinear", 0), ("gru", 1), ("mlp", 1), ("dlinear", 1), ("gru", 2)]


def jac_ms(models, X, reps=3):
    """Median time (ms) of one Jacobian per model and instance, at the original inputs."""
    ts = []
    for _ in range(reps):
        t0 = time.time()
        for m in models:
            jacobian(m, X)
        ts.append(time.time() - t0)
    return 1000 * float(np.median(ts)) / (len(models) * max(len(X), 1))


def one_setting(a, seed, back, horizon, ks, tag, var):
    P = prepare(a, seed, back=back, horizon=horizon)
    models = []
    for j, (kind, k) in enumerate(POOL[:max(ks)]):
        m, _ = train(kind, P, 1000 * seed + 17 * k + j, a.epochs)
        models.append(m)
    X, Lq, Uq, ctx, _ = instances(models[0], P, a, seed)
    if len(X) == 0:
        print(f"  [{tag}] no violating windows, skipped")
        return []
    kw = method_kwargs(a)
    rows = []
    for K in ks:
        mods = models[:K]
        jm = jac_ms(mods, X[:20])
        for name, fn, k2 in (("qp", qp_counterfactual, kw["qp"]), ("forecastcf", forecastcf, kw["cf"])):
            out = fn(mods, X, Lq, Uq, ctx, **k2)
            f = out["found"].astype(bool)
            rows.append(dict(sweep=var, back=P["back"], horizon=P["horizon"], K=K, seed=seed, method=name,
                             n_vars=P["back"], n_rows=2 * K * P["horizon"] + 2 * P["back"], n=len(X),
                             runtime_ms=1000 * out["runtime"] / len(X), found_rate=float(f.mean()),
                             mean_iters=float(out["iters"][f].mean()) if f.any() else np.nan,
                             jac_ms_per_model=jm))
        print(f"  [{tag}] K={K}: " + " ".join(f"{r['method']}={r['runtime_ms']:.1f}ms" for r in rows[-2:]), flush=True)
    return rows


def report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(os.path.join(a.out, "scaling.csv"))
    cols = ["runtime_ms", "found_rate", "mean_iters", "jac_ms_per_model"]
    # ---- LaTeX table: one block per sweep
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Run time of the QP method and of ForecastCF against window length $L$, horizon $H$ and number of "
             r"jointly constrained models $K$ (" + a.dataset.upper().replace("_", r"\_") + r", ms per explained window, "
             r"mean$\pm$sd over seeds). The QP has $L$ variables and $2KH{+}2L$ constraint rows; ``it.'' is the mean "
             r"number of linearise-and-solve iterations.}", r"\label{tab:scaling}", r"\small",
             r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{QP size} & \multicolumn{3}{c}{QP} & ForecastCF \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}",
             r"Sweep & $(L,H,K)$ & vars & rows & ms & it. & found & ms \\", r"\midrule"]
    for var in ("L", "H", "K"):
        sub = df[df["sweep"] == var]
        if sub.empty:
            continue
        q = mean_sd(sub[sub["method"] == "qp"], ["back", "horizon", "K"], cols + ["n_vars", "n_rows"])
        c = mean_sd(sub[sub["method"] == "forecastcf"], ["back", "horizon", "K"], ["runtime_ms"])
        m = q.merge(c, on=["back", "horizon", "K"], suffixes=("", "_cf"))
        m = m.sort_values({"L": "back", "H": "horizon", "K": "K"}[var])
        for _, r in m.iterrows():
            lines.append(f"{var} & $({int(r['back'])},{int(r['horizon'])},{int(r['K'])})$ & {int(r['n_vars'])} & "
                         f"{int(r['n_rows'])} & {fmt(r['runtime_ms'], r['runtime_ms_sd'], 0)} & "
                         f"{fmt(r['mean_iters'], None, 1)} & {r['found_rate']:.2f} & "
                         f"{fmt(r['runtime_ms_cf'], r['runtime_ms_sd_cf'], 0)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(a.out, "scaling_table.tex"), "w").write("\n".join(lines) + "\n")
    # ---- figure: three panels (L, H, K) on log-log axes, QP and ForecastCF
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    style = {("qp", 1): ("tab:orange", "o", "-"), ("qp", 3): ("tab:blue", "s", "-"),
             ("forecastcf", 1): ("0.5", "o", "--"), ("forecastcf", 3): ("0.2", "s", ":")}
    names = {("qp", 1): "QP-1", ("qp", 3): "QP-3", ("forecastcf", 1): "ForecastCF-M", ("forecastcf", 3): "ForecastCF-3"}
    for ax, var, xcol, xl in zip(axes, ("L", "H", "K"), ("back", "horizon", "K"),
                                 ("input length $L$", "horizon $H$", "models $K$")):
        sub = df[df["sweep"] == var]
        for (meth, K), (col, mk, ls) in style.items():
            s = sub[(sub["method"] == meth) & (sub["K"] == K)] if var != "K" else sub[sub["method"] == meth]
            if var == "K":
                if K != 3:  # one line per method over K (K is the x variable)
                    continue
                label = {"qp": "QP", "forecastcf": "ForecastCF"}[meth]
                col, mk, ls = ("tab:blue", "s", "-") if meth == "qp" else ("0.3", "s", ":")
            else:
                label = names[(meth, K)]
            if s.empty:
                continue
            g = s.groupby(xcol)["runtime_ms"].agg(["mean", "std"]).reset_index()
            ax.errorbar(g[xcol], g["mean"], yerr=g["std"].fillna(0), color=col, marker=mk, ms=3.5, ls=ls, lw=1.2,
                        capsize=1.5, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.grid(True, which="major", ls=":", alpha=0.5)
        ax.legend(fontsize=6, frameon=False)
    axes[0].set_ylabel("ms per window")
    xt = {"L": sorted(df[df["sweep"] == "L"]["back"].unique()), "H": sorted(df[df["sweep"] == "H"]["horizon"].unique()),
          "K": sorted(df[df["sweep"] == "K"]["K"].unique())}
    for ax, var in zip(axes, ("L", "H", "K")):
        if xt[var]:
            ax.set_xticks(xt[var])
            ax.set_xticklabels([str(int(v)) for v in xt[var]], fontsize=6)
            ax.minorticks_off()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_scaling.pdf"))
    print(f"wrote {a.out}/scaling_table.tex and fig_scaling.pdf")


def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--backs", default="30,60,120,240")
    ap.add_argument("--horizons", default="12,24,56,96")
    ap.add_argument("--ks", default="1,3,5,7")
    ap.set_defaults(n_eval=50, epochs=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "scaling.csv")
    if not a.report_only:
        from exp_common import CONFIG
        d0 = CONFIG[a.dataset]
        rows = []
        for seed in [int(s) for s in a.seeds.split(",")]:
            for L in [int(v) for v in a.backs.split(",")]:
                rows += one_setting(a, seed, L, d0["horizon"], [1, 3], f"seed{seed} L={L}", "L")
            for H in [int(v) for v in a.horizons.split(",")]:
                rows += one_setting(a, seed, d0["back"], H, [1, 3], f"seed{seed} H={H}", "H")
            rows += one_setting(a, seed, d0["back"], d0["horizon"], [int(v) for v in a.ks.split(",")],
                                f"seed{seed} K-sweep", "K")
            pd.DataFrame(rows).to_csv(path, index=False)  # write after every seed
    report(a)


if __name__ == "__main__":
    main()
