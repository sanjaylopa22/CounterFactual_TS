"""Proposed method: iterative constrained projection (linearise + solve a convex QP), replacing gradient descent.

At the current input x_c (= x0 + delta) every forecaster k is linearised: f_k(x_c + s) ~ f_k(x_c) + J_k s.
We solve, for the step s,

    min_s   ||delta + s||_1 + lam * sum_t (d_{t+1} - d_t)^2,      d = delta + s
    s.t.    L + eps <= f_k(x_c) + J_k s <= U - eps    for ALL models k and ALL forecast steps (hard bounds)
            s = 0 on immutable positions;  x_c + s inside the feasible box;  |s| <= rho (trust region)

then re-linearise and repeat until the TRUE forecasts of all models are inside [L, U].
 * exact for linear forecasters (DLinear): one QP gives the optimum, and an infeasible QP is an exact proof that no
   edit within the box reaches the band;
 * for non-linear forecasters, infeasibility at iteration 0 (no trust region) is reported as `infeasible_local`:
   a certificate for the linearisation at the original input only (not a global proof);
 * K models only add rows to the constraints (robustness across models costs one extra block of Jacobian rows each).
"""
import time

import cvxpy as cp
import numpy as np

from ..models import jacobian


class QPStep:
    """One DPP-parametrised problem, compiled once and re-used (fast re-solves)."""

    def __init__(self, back, rows, lam):
        self.s = cp.Variable(back)
        P = lambda *shape, **kw: cp.Parameter(shape, **kw)  # noqa: E731
        self.J, self.f0, self.Lo, self.Hi = P(rows, back), P(rows), P(rows), P(rows)
        self.d0, self.slo, self.shi = P(back), P(back), P(back)  # slo/shi: step bounds (feasible box, trust region,
        pred = self.f0 + self.J @ self.s                           # and 0 on immutable positions, all folded in)
        cons = [pred >= self.Lo, pred <= self.Hi, self.s >= self.slo, self.s <= self.shi]
        d = self.d0 + self.s
        obj = cp.norm1(d) + (lam * cp.sum_squares(cp.diff(d)) if lam > 0 else 0)
        self.prob = cp.Problem(cp.Minimize(obj), cons)
        assert self.prob.is_dcp(dpp=True), "problem is not DPP"

    def solve(self):
        # Clarabel (interior point): robust on this LP/QP and returns exact infeasibility certificates;
        # OSQP stalled (user_limit) on the same problems with fixed positions.
        try:
            self.prob.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            return "error"
        return self.prob.status


def qp_counterfactual(models, X, L, U, ctx, max_iter=8, eps0=1e-3, rho0=10.0, lam=1.0):
    """X (N,back); L,U (N,h). Returns dict(cf, found, iters, status, runtime). status in
    found | infeasible_local | max_iter | solver_error."""
    t0 = time.time()
    N, back = X.shape
    h = L.shape[1]
    K = len(models)
    lo, hi = ctx["fbox"]
    step = QPStep(back, K * h, lam)
    free = (~ctx["imm"]).astype(float)
    delta = np.zeros((N, back))
    status = np.array(["pending"] * N, dtype=object)
    iters = np.full(N, -1)
    eps = np.full(N, float(eps0))
    rho = np.full(N, float(rho0))
    prev_v = np.full(N, np.inf)
    active = np.arange(N)
    for it in range(max_iter + 1):
        if active.size == 0:
            break
        Xc = X[active] + delta[active]
        fs, Js = zip(*[jacobian(m, Xc) for m in models])
        F, J = np.stack(fs, 1), np.stack(Js, 1)  # (A,K,h), (A,K,h,back)
        Lb, Ub = L[active][:, None, :], U[active][:, None, :]
        viol = np.maximum(Lb - F, 0) + np.maximum(F - Ub, 0)
        v = viol.sum((1, 2))
        done = v <= 0.0
        status[active[done]] = "found"
        iters[active[done]] = it
        if it == max_iter:
            status[active[~done]] = "max_iter"
            break
        keep = []
        for j in np.flatnonzero(~done):
            i = active[j]
            if v[j] > prev_v[i]:  # linearisation overshoot: damp the trust region
                rho[i] = max(0.5 * rho[i], 1e-3) if rho[i] < rho0 else 0.5
            prev_v[i] = v[j]
            width = float((U[i] - L[i]).min())
            for attempt in range(3):
                e = min(eps[i], 0.25 * width)
                step.J.value = J[j].reshape(K * h, back)
                step.f0.value = F[j].reshape(-1)
                step.Lo.value = np.tile(L[i] + e, K)
                step.Hi.value = np.tile(U[i] - e, K)
                step.d0.value = delta[i]
                step.slo.value = np.maximum(lo - Xc[j], -rho[i]) * free
                step.shi.value = np.minimum(hi - Xc[j], rho[i]) * free
                st = step.solve()
                if st in ("optimal", "optimal_inaccurate") and step.s.value is not None:
                    break
                if st in ("infeasible", "infeasible_inaccurate", "unbounded"):
                    if it == 0 or attempt == 2:
                        break
                    rho[i], eps[i] = rho0, eps[i] * 0.5  # retry: open the trust region, relax the margin
                else:
                    break
            if st in ("optimal", "optimal_inaccurate") and step.s.value is not None:
                delta[i] += step.s.value
                keep.append(j)
            elif st in ("infeasible", "infeasible_inaccurate"):
                status[i] = "infeasible_local"
            else:
                status[i] = "solver_error"
        active = active[keep]
    f = status == "found"
    cf = np.full(X.shape, np.nan, np.float32)
    cf[f] = (X[f] + delta[f]).astype(np.float32)
    return dict(cf=cf, found=f, iters=iters, status=status, runtime=time.time() - t0)
