#!/usr/bin/env python
"""Appendix: number and diversity of the models that are optimised jointly (supports Prop. 3 and the transfer conditions).

    python run_kmodels.py --dataset nn5 --data-root ./dataset --out ./out_kmodels --seeds 0,1,2

The explained model is always gru_s0 (so every condition explains the same windows). The optimisation set has K models:
    same architecture : gru_s0 + (K-1) further GRUs trained with other seeds
    mixed architecture: gru_s0, mlp_s0, dlinear_s0, patchtst, tide  (first K of them; K=3 is the main QP-3 set)
K=1 is identical in both conditions and is run once ("single").
Methods: qp (K models, hard band, margin) and forecastcf (K models, same margin) -- the gradient counterpart.

Held-out models (never optimised, same for every condition):
    held (same families, fresh seeds): gru_h, mlp_h, dlinear_h        -> validity_held
    unseen architectures:              tsmixer, tft                    -> xvalid_tsmixer, xvalid_tft

Output: <out>/kmodels.csv (raw), kmodels_table.tex, fig_kmodels.pdf
"""
import argparse
import os

import numpy as np
import pandas as pd

from cfts.methods import forecastcf, qp_counterfactual
from cfts.metrics import evaluate
from exp_common import common_args, fmt, instances, method_kwargs, mean_sd, prepare, train


def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--ks", default="1,3,5")
    ap.set_defaults(n_eval=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "kmodels.csv")
    ks = [int(v) for v in a.ks.split(",")]
    assert max(ks) <= 5, "the mixed-architecture set has 5 models (gru, mlp, dlinear, patchtst, tide)"
    if not a.report_only:
        rows = []
        for seed in [int(s) for s in a.seeds.split(",")]:
            P = prepare(a, seed)
            models, names, acc = [], [], {}

            def add(kind, tag, seed_int):
                m, tmse = train(kind, P, seed_int, a.epochs)
                models.append(m)
                names.append(tag)
                acc[tag] = tmse
                print(f"[seed {seed}] trained {tag}: test mse {tmse:.5f}", flush=True)
                return len(models) - 1

            b = 1000 * seed + 3000
            i_gru0 = add("gru", "gru_s0", 1000 * seed)
            same = [add("gru", f"gru_s{j}", b + j) for j in range(1, max(ks))]
            mixed = [add(k, f"{k}_opt", b + 100 + j) for j, k in enumerate(["mlp", "dlinear", "patchtst", "tide"])]
            held = [add("gru", "gru_h", b + 200), add("mlp", "mlp_h", b + 201), add("dlinear", "dlinear_h", b + 202)]
            extra = {"tsmixer": add("tsmixer", "tsmixer", b + 300), "tft": add("tft", "tft", b + 301)}

            X, Lq, Uq, ctx, _ = instances(models[i_gru0], P, a, seed)
            print(f"[seed {seed}] explaining {len(X)} windows", flush=True)
            if len(X) == 0:
                continue
            kw = method_kwargs(a)
            conds = {"same": [i_gru0] + same, "mixed": [i_gru0] + mixed}
            for K in ks:
                for cond in (["single"] if K == 1 else ["same", "mixed"]):
                    opt = [i_gru0] if K == 1 else conds[cond][:K]
                    for meth, fn, k2 in (("qp", qp_counterfactual, kw["qp"]), ("forecastcf", forecastcf, kw["cf"])):
                        out = fn([models[i] for i in opt], X, Lq, Uq, ctx, **k2)
                        res = evaluate(out, X, Lq, Uq, models, opt, held, ctx, extra=extra)
                        res.update(seed=seed, K=K, cond=cond, method=meth, opt=",".join(names[i] for i in opt))
                        rows.append(res)
                        print(f"  K={K} {cond:6s} {meth:10s} held={res['validity_held']:.3f} "
                              f"unseen=({res['xvalid_tsmixer']:.3f},{res['xvalid_tft']:.3f}) "
                              f"opt={res['validity_opt']:.3f} L1={res['prox_l1']:.4f} "
                              f"unreach={res['unreachable']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
    report(a, path, ks)


def report(a, path, ks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(path)
    df["unseen"] = df[["xvalid_tsmixer", "xvalid_tft"]].mean(axis=1)
    cols = ["validity_opt", "validity_held", "unseen", "prox_l1", "unreachable"]
    s = mean_sd(df, ["method", "cond", "K"], cols)
    s["o"] = s["cond"].map({"single": 0, "same": 1, "mixed": 2})
    s = s.sort_values(["method", "K", "o"])
    lab = {"single": "one model", "same": "same arch.", "mixed": "mixed arch."}
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Number and diversity of the jointly optimised models ($K$) on " + a.dataset.upper().replace("_", r"\_")
             + r". Validity on the optimised models, on held-out models of the same families (fresh seeds), and on two "
             r"unseen architectures (mean of TSMixer and TFT); edit size $\ell_1$ per input step and share of "
             r"windows without a returned edit (``none''). Mean$\pm$sd over seeds.}", r"\label{tab:kmodels}", r"\small",
             r"\begin{tabular}{llrcccccc}", r"\toprule",
             r"Method & Set & $K$ & opt. & held-out & unseen & $\ell_1$ & none \\", r"\midrule"]
    for meth, nm in (("qp", "QP"), ("forecastcf", "ForecastCF")):
        for _, r in s[s["method"] == meth].iterrows():
            lines.append(f"{nm} & {lab[r['cond']]} & {int(r['K'])} & {r['validity_opt']:.2f} & "
                         f"{fmt(r['validity_held'], r['validity_held_sd'], 2)} & "
                         f"{fmt(r['unseen'], r['unseen_sd'], 2)} & {fmt(r['prox_l1'], None, 3)} & "
                         f"{r['unreachable']:.2f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(a.out, "kmodels_table.tex"), "w").write("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=False)
    sty = {("qp", "same"): ("tab:blue", "s", "-"), ("qp", "mixed"): ("tab:blue", "o", "--"),
           ("forecastcf", "same"): ("0.3", "s", "-"), ("forecastcf", "mixed"): ("0.3", "o", "--")}
    for ax, col, title in zip(axes, ("validity_held", "unseen", "prox_l1"),
                              ("held-out validity", "unseen-architecture validity", r"edit size $\ell_1$")):
        for (meth, cond), (c, mk, ls) in sty.items():
            sub = s[(s["method"] == meth) & ((s["cond"] == cond) | (s["cond"] == "single"))].sort_values("K")
            ax.errorbar(sub["K"], sub[col], yerr=sub[col + "_sd"].fillna(0), color=c, marker=mk, ms=3.5, ls=ls, lw=1.2,
                        capsize=1.5, label=f"{'QP' if meth == 'qp' else 'ForecastCF'}, {lab[cond]}")
        ax.set_xticks(ks)
        ax.set_xlabel("optimised models $K$")
        ax.set_title(title, fontsize=8, loc="left")
        ax.grid(True, ls=":", alpha=0.5)
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_kmodels.pdf"))
    print(f"wrote {a.out}/kmodels_table.tex and fig_kmodels.pdf")


if __name__ == "__main__":
    main()
