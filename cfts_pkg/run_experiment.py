#!/usr/bin/env python
"""Run the full counterfactual benchmark on ONE dataset.

    python run_experiment.py --dataset cif2016 --data-root ./data --out ./out --seeds 0,1,2,3,4

Per seed it (1) builds windows, (2) trains 6 forecasters (gru/mlp/dlinear x 2 seeds), (3) defines per-step target
bounds, (4) picks test windows whose primary forecast violates the bounds, (5) runs every method, (6) scores it.

Model roles (so that robustness is measured on models NO method used):
    index 0 gru_s0   primary model, optimised by every method
    index 1 mlp_s0   |  added to the optimisation set only by the *_ens / qp3 methods
    index 2 dlinear_s0 |
    index 3,4,5      gru_s1, mlp_s1, dlinear_s1 = HELD-OUT models for cross-model validity
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfts.bounds import make_bounds, select_instances  # noqa: E402
from cfts.data import CONFIG, RUN_DEFAULTS, load_series, make_splits, subsample  # noqa: E402
from cfts.methods import basenn, baseshift, forecastcf, qp_counterfactual  # noqa: E402
from cfts.metrics import evaluate  # noqa: E402
from cfts.models import predict, train_forecaster  # noqa: E402

ROLES = [("gru", 0), ("mlp", 0), ("dlinear", 0), ("gru", 1), ("mlp", 1), ("dlinear", 1)]
EXTRA_ALL = "patchtst,tide,tsmixer,tft,doflow"
ALL_METHODS = ["basenn", "baseshift", "forecastcf", "forecastcf_m", "forecastcf_ens", "qp1", "qp3"]


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(CONFIG))
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default="./out")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--band", default="percentile:0.25,0.75",
                    help="percentile:lo,hi (quantiles of train forecasts per step) or abs:lo,hi (raw units, e.g. abs:18,25)")
    ap.add_argument("--n-eval", type=int, default=200, help="max test windows explained per seed")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-train-windows", type=int, default=30000)
    ap.add_argument("--max-series", type=int, default=-1, help="-1 = dataset default, 0 = all")
    ap.add_argument("--back", type=int, default=None)
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--mutable-last", type=int, default=0, help="only the last q input steps may change (0 = all)")
    ap.add_argument("--qp-lam", type=float, default=1.0, help="smoothness weight of the QP objective")
    ap.add_argument("--box-pad", type=float, default=0.1, help="feasible box = training range widened by this fraction on each side (default 0.1 = main runs)")
    ap.add_argument("--qp-max-iter", type=int, default=8)
    ap.add_argument("--save-forecasts", action="store_true", help="also store the forecasts of ALL models on the original and counterfactual inputs (for plot_intro.py)")
    ap.add_argument("--cf-steps", type=int, default=300)
    ap.add_argument("--cf-lr", type=float, default=0.01)
    ap.add_argument("--margin", type=float, default=0.01, help="safety margin inside the band (scaled units) for forecastcf_m, forecastcf_ens, qp1, qp3; same value for all so the comparison is fair")
    ap.add_argument("--extra-archs", default="",
                    help=f"comma list from {EXTRA_ALL}: trained once per seed and used ONLY as extra held-out models "
                         "(no method optimises on them); adds columns xvalid_<arch> to metrics.csv")
    ap.add_argument("--primary-arch", default="gru",
                    help="architecture of model 0 (the primary / optimised model): gru, mlp, dlinear or one of the extra archs")
    ap.add_argument("--sodra-file", default=None)
    ap.add_argument("--sodra-target", default=None, help="column name of the Kappa number (default: last column)")
    return ap.parse_args()


def main():
    a = get_args()
    cfg = dict(CONFIG[a.dataset])
    back, horizon = a.back or cfg["back"], a.horizon or cfg["horizon"]
    max_series = RUN_DEFAULTS[a.dataset]["max_series"] if a.max_series < 0 else (a.max_series or None)
    methods = a.methods.split(",")
    print(f"== {a.dataset}: back={back} horizon={horizon} band={a.band} max_series={max_series} methods={methods}")
    series = load_series(a.dataset, a.data_root, sodra_file=a.sodra_file, sodra_target=a.sodra_target)
    print(f"loaded {len(series)} series, lengths min/median/max = "
          f"{min(map(len, series))}/{int(np.median(list(map(len, series))))}/{max(map(len, series))}")
    for seed in [int(s) for s in a.seeds.split(",")]:
        t0 = time.time()
        odir = os.path.join(a.out, a.dataset, f"seed{seed}")
        os.makedirs(odir, exist_ok=True)
        d = make_splits(series, back, horizon, max_series=max_series, seed=seed)
        tr, va, te = subsample(d["train"], a.max_train_windows, seed), subsample(d["val"], 20000, seed), d["test"]
        print(f"[seed {seed}] windows train/val/test = {len(d['train']['X'])}/{len(d['val']['X'])}/{len(te['X'])} "
              f"(train used: {len(tr['X'])})")
        models, acc = [], []
        roles = [(a.primary_arch, 0)] + ROLES[1:]
        for kind, k in roles:
            m, vmse = train_forecaster(kind, back, horizon, tr["X"], tr["Y"], va["X"], va["Y"],
                                       seed=1000 * seed + 17 * k + len(acc), epochs=a.epochs)
            tmse = float(((predict(m, te["X"][:20000]) - te["Y"][:20000]) ** 2).mean())
            naive = float(((te["X"][:20000, -1:] - te["Y"][:20000]) ** 2).mean())
            acc.append(dict(model=f"{kind}_s{k}", val_mse=vmse, test_mse=tmse, naive_last_value_mse=naive))
            models.append(m)
        extra = {}
        for j, kind in enumerate([e for e in a.extra_archs.split(",") if e]):
            m, vmse = train_forecaster(kind, back, horizon, tr["X"], tr["Y"], va["X"], va["Y"],
                                       seed=1000 * seed + 500 + j, epochs=a.epochs)
            tmse = float(((predict(m, te["X"][:20000]) - te["Y"][:20000]) ** 2).mean())
            naive = float(((te["X"][:20000, -1:] - te["Y"][:20000]) ** 2).mean())
            acc.append(dict(model=f"{kind}_extra", val_mse=vmse, test_mse=tmse, naive_last_value_mse=naive))
            extra[kind] = len(models)
            models.append(m)
        pd.DataFrame(acc).to_csv(os.path.join(odir, "forecast_accuracy.csv"), index=False)
        print(pd.DataFrame(acc).round(5).to_string(index=False))

        L, U = make_bounds(a.band, models[0], tr["X"], te["sid"], d["scales"], horizon)
        idx = select_instances(models[0], te["X"], L, U, a.n_eval, seed)
        viol_rate = float(np.mean(~(((predict(models[0], te["X"]) >= L - 1e-9) & (predict(models[0], te["X"]) <= U + 1e-9)).all(1))))
        print(f"[seed {seed}] test windows violating the band (primary model): {viol_rate:.3f}; explaining {len(idx)}")
        if len(idx) == 0:
            print("  nothing to explain; try another --band")
            continue
        X, Lq, Uq = te["X"][idx], L[idx], U[idx]
        imm = np.zeros(back, bool)
        if a.mutable_last:
            imm[:back - a.mutable_last] = True
        rng_x = float(tr["X"].max() - tr["X"].min())
        ctx = dict(fbox=(float(tr["X"].min() - a.box_pad * rng_x), float(tr["X"].max() + a.box_pad * rng_x)), imm=imm,
                   Xtrain=tr["X"])
        opt1, opt3, held = [0], [0, 1, 2], [3, 4, 5]
        runs = {
            "basenn": (basenn, opt1, {}),
            "baseshift": (baseshift, opt1, {}),
            "forecastcf": (forecastcf, opt1, dict(steps=a.cf_steps, lr=a.cf_lr, margin=0.0)),
            "forecastcf_m": (forecastcf, opt1, dict(steps=a.cf_steps, lr=a.cf_lr, margin=a.margin)),
            "forecastcf_ens": (forecastcf, opt3, dict(steps=a.cf_steps, lr=a.cf_lr, margin=a.margin)),
            "qp1": (qp_counterfactual, opt1, dict(max_iter=a.qp_max_iter, lam=a.qp_lam, eps0=a.margin)),
            "qp3": (qp_counterfactual, opt3, dict(max_iter=a.qp_max_iter, lam=a.qp_lam, eps0=a.margin)),
        }
        rows = []
        for name in methods:
            fn, opt, kw = runs[name]
            out = fn([models[i] for i in opt], X, Lq, Uq, ctx, **kw)
            res = evaluate(out, X, Lq, Uq, models, opt, held, ctx, extra=extra)
            res.update(dataset=a.dataset, seed=seed, method=name, optimised_on=",".join(map(str, opt)))
            rows.append(res)
            fx = {}
            if a.save_forecasts:  # forecasts of every model (explained, optimisation, held-out, extra) before / after the edit
                cfz = np.where(np.isnan(out["cf"]), X, out["cf"]).astype(np.float32)
                fx = dict(F_orig=np.stack([predict(m, X) for m in models]).astype(np.float32),
                          F_cf=np.stack([predict(m, cfz) for m in models]).astype(np.float32))
            np.savez_compressed(os.path.join(odir, f"cf_{name}.npz"), idx=idx, X=X, cf=out["cf"], found=out["found"],
                                status=out["status"].astype(str), L=Lq, U=Uq, **fx)
            print(f"  {name:15s} valid_opt={res['validity_opt']:.3f} valid_held={res['validity_held']:.3f} "
                  f"prox_l1={res['prox_l1']:.4f} sparsity={res['sparsity']:.3f} runtime={res['runtime_ms']:.1f} ms/inst "
                  f"unreachable={res['unreachable']:.3f}")
            if extra:
                print("      held-out other architectures: " + " ".join(f"{k}={res['xvalid_' + k]:.3f}" for k in extra))
        pd.DataFrame(rows).to_csv(os.path.join(odir, "metrics.csv"), index=False)
        json.dump(dict(vars(a), back=back, horizon=horizon, n_explained=int(len(idx)), viol_rate=viol_rate,
                       seconds=time.time() - t0), open(os.path.join(odir, "config.json"), "w"), indent=1)
        print(f"[seed {seed}] done in {time.time() - t0:.0f}s -> {odir}")


if __name__ == "__main__":
    main()
