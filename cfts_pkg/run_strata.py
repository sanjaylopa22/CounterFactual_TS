#!/usr/bin/env python
"""Appendix: validity and edit size by difficulty stratum. NO new method runs: it reads the finished main runs.

    python run_strata.py --out ./out --datasets nn5,tourism,cif2016,m4_finance --data-root ./dataset --report ./out_strata

Difficulty of an explained window = how far the explained model's forecast is from the band, relative to the band
width, averaged over forecast steps:   d = mean_t [ (max(L_t-f_t,0) + max(f_t-U_t,0)) / (U_t-L_t) ].
Windows are cut into --bins equal-count strata of d (cut points per dataset, pooled over seeds and methods; all methods
explain the same windows). Per stratum and method it reports (mean and sd over seeds):
    returned   share of windows with a returned counterfactual (validity on the optimised models)
    none       share with status infeasible_local (QP only)
    l1         mean |edit| per input step over returned counterfactuals (scaled units)
    held       validity on the held-out models gru_s1, mlp_s1, dlinear_s1 (only if the run used --save-forecasts)

The forecast of the explained model is taken from cf_*.npz (F_orig) when the run saved forecasts; otherwise the
explained model (gru_s0) is retrained with the seed formula of run_experiment.py and CHECKED: all explained windows
must violate the band under the retrained model, else the seed is skipped (re-run the main experiment with
--save-forecasts, or pass --force to keep it anyway).

Output: <report>/strata_instances.csv, strata_table.tex, fig_strata.pdf
"""
import argparse
import glob
import json
import os
from argparse import Namespace

import numpy as np
import pandas as pd

from exp_common import mean_sd, prepare, train

METHODS = ["forecastcf", "qp1", "qp3"]
NAMES = {"forecastcf": "ForecastCF", "forecastcf_m": "ForecastCF-M", "forecastcf_ens": "ForecastCF-3",
         "qp1": "QP-1", "qp3": "QP-3"}


def explained_forecast(odir, cfg, seed, data_root, force):
    """Forecast of the explained model on the explained windows: from F_orig, else by retraining gru_s0."""
    z0 = np.load(os.path.join(odir, f"cf_{cfg['_methods'][0]}.npz"), allow_pickle=True)
    X, L, U = z0["X"], z0["L"], z0["U"]
    if "F_orig" in z0.files:
        return z0["F_orig"][0], L, U, "saved"
    from cfts.models import predict
    a = Namespace(dataset=cfg["dataset"], data_root=data_root or cfg["data_root"], max_series=cfg["max_series"],
                  max_train_windows=cfg["max_train_windows"], sodra_file=cfg.get("sodra_file"),
                  sodra_target=cfg.get("sodra_target"))
    P = prepare(a, seed, back=cfg["back"], horizon=cfg["horizon"])
    m, _ = train(cfg.get("primary_arch", "gru"), P, 1000 * seed, cfg["epochs"])
    F = predict(m, X)
    viol = (~((F >= L - 1e-9) & (F <= U + 1e-9)).all(1)).mean()
    if viol < 0.999 and not force:
        print(f"  seed {seed}: retrained model violates the band on only {viol:.3f} of the explained windows "
              f"-> not the same model; skipped (use --save-forecasts in the main run, or --force)")
        return None, L, U, "mismatch"
    return F, L, U, f"retrained(viol={viol:.3f})"


def collect(args):
    rows = []
    for ds in args.datasets.split(","):
        for odir in sorted(glob.glob(os.path.join(args.out, ds, "seed*"))):
            seed = int(os.path.basename(odir).replace("seed", ""))
            cfg = json.load(open(os.path.join(odir, "config.json")))
            have = [m for m in args.methods.split(",") if os.path.exists(os.path.join(odir, f"cf_{m}.npz"))]
            if not have:
                continue
            cfg["_methods"] = have
            F, L, U, how = explained_forecast(odir, cfg, seed, args.data_root, args.force)
            if F is None:
                continue
            width = np.maximum(U - L, 1e-9)
            d = ((np.maximum(L - F, 0) + np.maximum(F - U, 0)) / width).mean(1)
            print(f"{ds} seed{seed}: {len(d)} windows, difficulty median {np.median(d):.3f} [{how}]")
            for m in have:
                z = np.load(os.path.join(odir, f"cf_{m}.npz"), allow_pickle=True)
                found = z["found"].astype(bool)
                l1 = np.where(found, np.abs(np.nan_to_num(z["cf"]) - z["X"]).mean(1), np.nan)
                held = np.full(len(d), np.nan)
                if "F_cf" in z.files and z["F_cf"].shape[0] >= 6:
                    ok = [((z["F_cf"][i] >= z["L"] - 1e-6) & (z["F_cf"][i] <= z["U"] + 1e-6)).all(1) for i in (3, 4, 5)]
                    held = found * np.mean(ok, 0)  # mean over the 3 held-out models; 0 if no counterfactual
                for i in range(len(d)):
                    rows.append(dict(dataset=ds, seed=seed, method=m, i=i, difficulty=float(d[i]),
                                     found=float(found[i]), none=float(str(z["status"][i]) == "infeasible_local"),
                                     l1=float(l1[i]), held=float(held[i])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./out", help="folder with <dataset>/seed*/ of the main run")
    ap.add_argument("--datasets", default="nn5,tourism,cif2016,m4_finance")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--data-root", default=None, help="only needed when the explained model has to be retrained")
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--report", default="./out_strata")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.report, exist_ok=True)
    path = os.path.join(args.report, "strata_instances.csv")
    if args.report_only and os.path.exists(path):
        df = pd.read_csv(path)
    else:
        df = collect(args)
        if df.empty:
            raise SystemExit("nothing collected")
        df.to_csv(path, index=False)
    report(df, args)


def report(df, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = [m for m in args.methods.split(",") if m in set(df["method"])]
    # equal-count strata per dataset, cut on the windows of the first method (all methods share the windows)
    df = df.copy()
    df["bin"] = -1
    edges = {}
    for ds, g in df.groupby("dataset"):
        ref = g[g["method"] == methods[0]]["difficulty"]
        e = np.unique(np.quantile(ref, np.linspace(0, 1, args.bins + 1)))
        e[0], e[-1] = -np.inf, np.inf
        edges[ds] = e
        df.loc[g.index, "bin"] = np.clip(np.searchsorted(e, g["difficulty"], side="right") - 1, 0, len(e) - 2)
    # per seed, bin and method rates; then mean and sd over seeds
    per = df.groupby(["dataset", "method", "bin", "seed"]).agg(
        n=("found", "size"), found=("found", "mean"), none=("none", "mean"), l1=("l1", "mean"),
        held=("held", "mean"), diff=("difficulty", "mean")).reset_index()
    s = mean_sd(per, ["dataset", "method", "bin"], ["found", "none", "l1", "held", "diff", "n"])
    has_held = s["held"].notna().any()

    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Validity and edit size by difficulty of the window. Difficulty is the distance of the explained "
             r"model's forecast from the band, relative to the band width and averaged over steps; windows are cut into "
             r"equal-count strata (1 = closest to the band). ``Returned'' is the share of windows with a returned "
             r"counterfactual; $\ell_1$ is over returned counterfactuals. Mean over seeds.}", r"\label{tab:strata}",
             r"\small", r"\begin{tabular}{ll" + "c" * (2 * len(methods)) + "}", r"\toprule",
             r" & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{NAMES[m]}}}" for m in methods) + r" \\",
             "".join(rf"\cmidrule(lr){{{3 + 2 * k}-{4 + 2 * k}}}" for k in range(len(methods))),
             r"Data & Stratum & " + " & ".join(r"returned & $\ell_1$" for _ in methods) + r" \\", r"\midrule"]
    for ds in sorted(s["dataset"].unique()):
        for b in sorted(s[s["dataset"] == ds]["bin"].unique()):
            cells = []
            for m in methods:
                r = s[(s["dataset"] == ds) & (s["method"] == m) & (s["bin"] == b)]
                cells += ([f"{r['found'].iloc[0]:.2f}", f"{r['l1'].iloc[0]:.3f}"] if len(r) else ["--", "--"])
            lines.append(f"{ds.upper().replace('_', chr(92) + '_') if b == 0 else ''} & {int(b) + 1} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(args.report, "strata_table.tex"), "w").write("\n".join(lines) + "\n")

    dss = sorted(s["dataset"].unique())
    rows_ = [("found", "returned share"), ("l1", r"edit size $\ell_1$")] + ([("held", "held-out validity")] if has_held else [])
    fig, axes = plt.subplots(len(rows_), len(dss), figsize=(7.2, 1.9 * len(rows_)), squeeze=False, sharex="col")
    col = {"forecastcf": "0.4", "forecastcf_m": "0.4", "forecastcf_ens": "0.2", "qp1": "tab:orange", "qp3": "tab:blue"}
    mk = {"forecastcf": "o", "forecastcf_m": "o", "forecastcf_ens": "s", "qp1": "^", "qp3": "s"}
    for j, ds in enumerate(dss):
        for i, (c, yl) in enumerate(rows_):
            ax = axes[i, j]
            for m in methods:
                g = s[(s["dataset"] == ds) & (s["method"] == m)].sort_values("bin")
                ax.errorbar(g["bin"] + 1, g[c], yerr=g[c + "_sd"].fillna(0), color=col[m], marker=mk[m], ms=3.5, lw=1.2,
                            capsize=1.5, ls="--" if m.startswith("forecastcf") else "-", label=NAMES[m])
            if i == 0:
                ax.set_title(ds.upper().replace("_", " "), fontsize=8, loc="left")
            if j == 0:
                ax.set_ylabel(yl, fontsize=7)
            if i == len(rows_) - 1:
                ax.set_xlabel("difficulty stratum", fontsize=7)
                ax.set_xticks(range(1, args.bins + 1))
            ax.grid(True, ls=":", alpha=0.5)
            ax.tick_params(labelsize=6)
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.report, "fig_strata.pdf"))
    print(f"wrote {args.report}/strata_table.tex and fig_strata.pdf")


if __name__ == "__main__":
    main()
