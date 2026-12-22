"""ForecastCF-style gradient baseline (Wang et al., ICDM 2023), written as a batch and with the bugs of the
first draft script fixed:
  * hinge loss on the bound violation of every forecast step (steps already inside the band contribute 0, which is
    the paper's step mask), not an MSE to a midpoint that can lie outside the model's output range;
  * validity is checked on the CURRENT counterfactual input (not on the original one);
  * the first valid iterate is returned (as in the paper) or None (found=False) when none is reached within `steps`.
`models` may hold several forecasters: the loss is then the SUM of their violations and validity needs all of them
(this is the fair gradient counterpart of the multi-model QP method, 'forecastcf_ens')."""
import time

import numpy as np
import torch


def forecastcf(models, X, L, U, ctx, steps=300, lr=0.01, margin=0.0):
    t0 = time.time()
    N, back = X.shape
    Xt = torch.tensor(X, dtype=torch.float32)
    Lt, Ut = torch.tensor(L, dtype=torch.float32), torch.tensor(U, dtype=torch.float32)
    free = torch.tensor(~ctx["imm"], dtype=torch.float32)
    lo, hi = ctx["fbox"]
    delta = torch.zeros_like(Xt, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    found = torch.zeros(N, dtype=torch.bool)
    iters = np.full(N, -1)
    cf = np.full((N, back), np.nan, np.float32)
    for it in range(steps + 1):
        xc = Xt + delta * free
        ys = [m(xc) for m in models]
        valid = torch.stack([((y >= Lt) & (y <= Ut)).all(1) for y in ys]).all(0)
        newly = valid & ~found
        if newly.any():
            cf[newly.numpy()] = xc.detach().numpy()[newly.numpy()]
            iters[newly.numpy()] = it
            found |= newly
        if found.all() or it == steps:
            break
        viol = sum(torch.relu(Lt + margin - y) + torch.relu(y - Ut + margin) for y in ys)  # (N, h)
        loss = (viol.sum(1) * (~found).float()).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():  # keep x + delta inside the feasible box
            delta.copy_(torch.clamp(Xt + delta, lo, hi) - Xt)
    f = found.numpy()
    return dict(cf=cf, found=f, iters=iters, status=np.where(f, "found", "max_iter").astype(object),
                runtime=time.time() - t0)
