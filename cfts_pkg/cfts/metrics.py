"""Counterfactual quality metrics.

validity_opt        share of ALL explained instances whose counterfactual is in the band at EVERY step under the models
                    the method optimised on (not-found counts as invalid)
xvalid_<arch>       validity under one extra architecture (patchtst, tide, tsmixer, tft, doflow) no method used
validity_held_all   mean of validity_held's 3 models and the extra architectures (equal weight per model)
validity_held       same, but averaged over HELD-OUT models that no method saw (= cross-model validity; the new metric)
stepval_held        mean share of forecast steps in the band under held-out models (original input if not found)
prox_l1 / prox_l2   mean |delta| per input step / RMS delta, in scaled units (only found instances)
sparsity            share of input steps with |delta| > 1e-3 (lower = more compact)
smoothness          mean |delta_{t+1}-delta_t|
plaus_ratio         mean 5-NN distance of the counterfactual to TRAIN windows / the same for the original input (<=1 good)
feasible            share of counterfactuals inside the feasible box
runtime_ms          wall time per explained instance
unreachable         share of instances the method declared unreachable (QP only)
"""
import numpy as np
import torch

from .models import predict

TOL = 1e-6


def _inband(m, X, L, U):
    P = predict(m, X)
    return (P >= L - TOL) & (P <= U + TOL)


def _knn(A, Xtr, k=5, bs=256):
    out = []
    Xt = torch.tensor(Xtr)
    for i in range(0, len(A), bs):
        d = torch.cdist(torch.tensor(A[i:i + bs], dtype=torch.float32), Xt)
        out.append(d.topk(k, largest=False).values.mean(1).numpy())
    return np.concatenate(out) / np.sqrt(A.shape[1])


def evaluate(out, X, L, U, models, opt_idx, held_idx, ctx, extra=None):
    N = len(X)
    f = out["found"].astype(bool)
    cf = np.where(f[:, None], out["cf"], X).astype(np.float32)
    delta = (cf - X)[f]
    res = dict(n=N, found_rate=float(f.mean()))
    ok_opt = np.ones(N, bool)
    for i in opt_idx:
        ok_opt &= _inband(models[i], cf, L, U).all(1)
    res["validity_opt"] = float((f & ok_opt).mean())
    held_v, held_s = [], []
    for i in held_idx:
        ib = _inband(models[i], cf, L, U)
        held_v.append(float((f & ib.all(1)).mean()))
        held_s.append(float(ib.mean()))
    res["validity_held"] = float(np.mean(held_v)) if held_v else np.nan
    res["stepval_held"] = float(np.mean(held_s)) if held_s else np.nan
    xs = {}
    for name, i in (extra or {}).items():  # extra architectures, never optimised on
        xs[name] = float((f & _inband(models[i], cf, L, U).all(1)).mean())
        res["xvalid_" + name] = xs[name]
    if xs:
        res["validity_held_all"] = float(np.mean(held_v + list(xs.values())))
    if f.any():
        res["prox_l1"] = float(np.abs(delta).mean())
        res["prox_l2"] = float(np.sqrt((delta ** 2).mean()))
        res["sparsity"] = float((np.abs(delta) > 1e-3).mean())
        res["smoothness"] = float(np.abs(np.diff(delta, axis=1)).mean())
        Xtr = ctx["Xtrain"][:20000]
        res["plaus_ratio"] = float(_knn(cf[f], Xtr).mean() / max(_knn(X[f], Xtr).mean(), 1e-12))
        lo, hi = ctx["fbox"]
        res["feasible"] = float(((cf[f] >= lo - 1e-6) & (cf[f] <= hi + 1e-6)).all(1).mean())
    else:
        for k in ("prox_l1", "prox_l2", "sparsity", "smoothness", "plaus_ratio", "feasible"):
            res[k] = np.nan
    res["runtime_ms"] = 1000 * out["runtime"] / max(N, 1)
    res["unreachable"] = float((out["status"] == "infeasible_local").mean())
    res["mean_iters"] = float(out["iters"][f].mean()) if f.any() else np.nan
    return res
