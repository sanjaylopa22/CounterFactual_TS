"""Target bounds [L_t, U_t] per forecast step, and selection of the instances that need a counterfactual."""
import numpy as np

from .models import predict


def parse_band(spec):
    """'percentile:0.25,0.75' -> per-step quantiles of the primary model's TRAIN forecasts (scaled units).
    'abs:18,25'              -> raw-unit band (e.g. the Kappa range), converted per series to scaled units."""
    kind, vals = spec.split(":")
    lo, hi = (float(v) for v in vals.split(","))
    assert kind in ("percentile", "abs") and lo < hi, spec
    return kind, lo, hi


def make_bounds(spec, primary, Xtr, sid_te, scales, horizon):
    """Returns L, U of shape (N_test, horizon) for every test window."""
    kind, lo, hi = parse_band(spec)
    n = len(sid_te)
    if kind == "percentile":
        P = predict(primary, Xtr)
        L = np.quantile(P, lo, axis=0)
        U = np.quantile(P, hi, axis=0)
        return np.tile(L, (n, 1)), np.tile(U, (n, 1))
    mn, sc = scales[sid_te, 0], scales[sid_te, 1]
    L = ((lo - mn) / sc)[:, None] * np.ones((1, horizon))
    U = ((hi - mn) / sc)[:, None] * np.ones((1, horizon))
    return L, U


def violating(primary, X, L, U, tol=1e-9):
    P = predict(primary, X)
    return ~(((P >= L - tol) & (P <= U + tol)).all(1))


def select_instances(primary, X, L, U, n_eval, seed=0):
    """Indices of test windows whose primary-model forecast leaves the band at >= 1 step (random subset of size n_eval)."""
    bad = np.flatnonzero(violating(primary, X, L, U))
    rng = np.random.default_rng(seed)
    if len(bad) > n_eval:
        bad = np.sort(rng.choice(bad, n_eval, replace=False))
    return bad
