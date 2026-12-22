"""Shared helpers for the appendix experiments (scaling, number of models, strata, forecaster size).

They re-use the main pipeline unchanged (same data split, same bands, same methods, same metrics) so that the
numbers are comparable with the main tables. Nothing here changes cfts/ or run_experiment.py.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfts.bounds import make_bounds, select_instances  # noqa: E402
from cfts.data import CONFIG, RUN_DEFAULTS, load_series, make_splits, subsample  # noqa: E402
from cfts.models import predict, train_forecaster  # noqa: E402

_SERIES = {}


def common_args(ap):
    """Arguments shared by all appendix scripts (same names and defaults as run_experiment.py)."""
    ap.add_argument("--dataset", default="nn5", choices=list(CONFIG))
    ap.add_argument("--data-root", default="./dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--band", default="percentile:0.25,0.75")
    ap.add_argument("--n-eval", type=int, default=100, help="explained windows per seed (main runs: 200)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-train-windows", type=int, default=30000)
    ap.add_argument("--max-series", type=int, default=-1, help="-1 = dataset default, 0 = all")
    ap.add_argument("--box-pad", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--qp-lam", type=float, default=1.0)
    ap.add_argument("--qp-max-iter", type=int, default=8)
    ap.add_argument("--cf-steps", type=int, default=300)
    ap.add_argument("--cf-lr", type=float, default=0.01)
    ap.add_argument("--sodra-file", default=None)
    ap.add_argument("--sodra-target", default=None)
    ap.add_argument("--report-only", action="store_true", help="skip the runs, rebuild table and figure from the CSV")
    return ap


def get_series(a):
    key = (a.dataset, a.data_root, a.sodra_file, a.sodra_target)
    if key not in _SERIES:
        _SERIES[key] = load_series(a.dataset, a.data_root, sodra_file=a.sodra_file, sodra_target=a.sodra_target)
    return _SERIES[key]


def prepare(a, seed, back=None, horizon=None):
    """Windows of one dataset and seed, exactly as in run_experiment.py."""
    cfg = CONFIG[a.dataset]
    back, horizon = back or cfg["back"], horizon or cfg["horizon"]
    max_series = RUN_DEFAULTS[a.dataset]["max_series"] if a.max_series < 0 else (a.max_series or None)
    d = make_splits(get_series(a), back, horizon, max_series=max_series, seed=seed)
    tr = subsample(d["train"], a.max_train_windows, seed)
    va = subsample(d["val"], 20000, seed)
    return dict(d=d, tr=tr, va=va, te=d["test"], back=back, horizon=horizon)


def train(kind, P, seed_int, epochs):
    """Train one forecaster of `kind` (a key of cfts.models.KINDS) on the prepared windows; returns (model, test_mse)."""
    tr, va, te = P["tr"], P["va"], P["te"]
    m, _ = train_forecaster(kind, P["back"], P["horizon"], tr["X"], tr["Y"], va["X"], va["Y"], seed=seed_int,
                            epochs=epochs)
    tmse = float(((predict(m, te["X"][:20000]) - te["Y"][:20000]) ** 2).mean())
    return m, tmse


def instances(primary, P, a, seed):
    """Band, violating test windows of the primary model (same rule as the main runs) and the method context."""
    tr, te, d = P["tr"], P["te"], P["d"]
    L, U = make_bounds(a.band, primary, tr["X"], te["sid"], d["scales"], P["horizon"])
    idx = select_instances(primary, te["X"], L, U, a.n_eval, seed)
    rng_x = float(tr["X"].max() - tr["X"].min())
    ctx = dict(fbox=(float(tr["X"].min() - a.box_pad * rng_x), float(tr["X"].max() + a.box_pad * rng_x)),
               imm=np.zeros(P["back"], bool), Xtrain=tr["X"])
    return te["X"][idx], L[idx], U[idx], ctx, idx


def method_kwargs(a):
    """Same settings as run_experiment.py for the two method families."""
    return dict(
        qp=dict(max_iter=a.qp_max_iter, lam=a.qp_lam, eps0=a.margin),
        cf=dict(steps=a.cf_steps, lr=a.cf_lr, margin=a.margin),
    )


def mean_sd(df, by, cols):
    """mean and sd over seeds of `cols`, grouped by `by` (list); returns a flat frame with <col> and <col>_sd."""
    g = df.groupby(by)[cols]
    out = g.mean().join(g.std(), rsuffix="_sd")
    return out.reset_index()


def fmt(m, s=None, nd=3):
    if pd.isna(m):
        return "--"
    return f"{m:.{nd}f}" if s is None or pd.isna(s) else f"{m:.{nd}f}$\\pm${s:.{nd}f}"
