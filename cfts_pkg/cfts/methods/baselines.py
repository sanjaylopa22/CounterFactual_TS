"""Non-gradient baselines from the ForecastCF paper, adapted to per-step bounds.
  basenn   : replace the input by the nearest TRAIN window whose forecast lies in the band at every step.
  baseshift: add a constant c to the whole input window; smallest |c| on a grid that makes the forecast valid."""
import time

import numpy as np
import torch

from ..models import predict


def basenn(models, X, L, U, ctx, max_pool=50000, seed=0):
    t0 = time.time()
    m = models[0]
    Xtr = ctx["Xtrain"]
    if len(Xtr) > max_pool:
        Xtr = Xtr[np.sort(np.random.default_rng(seed).choice(len(Xtr), max_pool, replace=False))]
    Ptr = [predict(mm, Xtr) for mm in models]
    N = len(X)
    cf = np.full(X.shape, np.nan, np.float32)
    found = np.zeros(N, bool)
    Xt = torch.tensor(X)
    Xtr_t = torch.tensor(Xtr)
    for i0 in range(0, N, 64):
        sl = slice(i0, min(N, i0 + 64))
        ok = np.ones((sl.stop - sl.start, len(Xtr)), bool)
        for P in Ptr:  # every optimised model must accept the replacement
            ok &= ((P[None] >= L[sl, None, :]) & (P[None] <= U[sl, None, :])).all(-1)
        d = torch.cdist(Xt[sl], Xtr_t).numpy()
        d[~ok] = np.inf
        j = d.argmin(1)
        has = np.isfinite(d[np.arange(len(j)), j])
        blk = cf[sl]  # view
        blk[has] = Xtr[j[has]]
        found[sl] = has
    return dict(cf=cf, found=found, iters=np.where(found, 0, -1), status=np.where(found, "found", "no_neighbour").astype(object),
                runtime=time.time() - t0)


def baseshift(models, X, L, U, ctx, grid=None):
    t0 = time.time()
    lo, hi = ctx["fbox"]
    grid = np.linspace(-1.0, 1.0, 401) if grid is None else grid
    grid = grid[np.argsort(np.abs(grid), kind="stable")]  # smallest |c| first
    N = len(X)
    cf = np.full(X.shape, np.nan, np.float32)
    found = np.zeros(N, bool)
    for c in grid:
        todo = np.flatnonzero(~found)
        if todo.size == 0:
            break
        Xc = np.clip(X[todo] + c, lo, hi).astype(np.float32)
        ok = np.ones(todo.size, bool)
        for m in models:
            P = predict(m, Xc)
            ok &= ((P >= L[todo]) & (P <= U[todo])).all(1)
        cf[todo[ok]] = Xc[ok]
        found[todo[ok]] = True
    return dict(cf=cf, found=found, iters=np.where(found, 0, -1), status=np.where(found, "found", "no_shift").astype(object),
                runtime=time.time() - t0)
