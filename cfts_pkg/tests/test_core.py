"""Fast tests on synthetic data (no dataset files needed):   python -m unittest discover -s tests -v   (~1 min)"""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cfts.bounds import select_instances  # noqa: E402
from cfts.data import make_splits  # noqa: E402
from cfts.methods import basenn, baseshift, forecastcf, qp_counterfactual  # noqa: E402
from cfts.methods.qp_cf import QPStep  # noqa: E402
from cfts.metrics import evaluate  # noqa: E402
from cfts.models import DLinear, MLPF, jacobian, predict, train_forecaster  # noqa: E402

BACK, H = 12, 4


def linear_model(seed=0):
    torch.manual_seed(seed)
    m = DLinear(BACK, H)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


def ctx_for(X, imm=None):
    return dict(fbox=(-2.0, 3.0), imm=np.zeros(BACK, bool) if imm is None else imm, Xtrain=X)


class TestData(unittest.TestCase):
    def test_no_leakage_and_scaling(self):
        rng = np.random.default_rng(0)
        series = [np.cumsum(rng.normal(size=200)) + 10 for _ in range(3)]
        d = make_splits(series, back=10, horizon=5)
        for k in (0, 1, 2):
            n, a, b = 200, 120, 160
            s = series[k]
            mn, sc = d["scales"][k]
            self.assertAlmostEqual(mn, s[:a].min())
            self.assertAlmostEqual(sc, s[:a].max() - s[:a].min())
            for split, lo, hi in (("train", 0, a), ("val", a, b), ("test", b, n)):
                m = d[split]["sid"] == k
                Y = d[split]["Y"][m]
                # every target window lies inside its chunk: reconstruct and compare with the raw series
                for y in Y[:5]:
                    raw = y * sc + mn
                    pos = [t for t in range(lo, hi - 5 + 1) if np.allclose(s[t:t + 5], raw, atol=1e-4)]
                    self.assertTrue(pos, "target window not inside its chunk")
        self.assertEqual(d["train"]["X"].shape[1], 10)


class TestQP(unittest.TestCase):
    def setUp(self):
        self.m = linear_model()
        rng = np.random.default_rng(1)
        self.X = rng.uniform(0, 1, (8, BACK)).astype(np.float32)
        P = predict(self.m, self.X)
        self.L, self.U = P + 0.05, P + 0.15  # all instances violate the band from below

    def test_dpp(self):
        self.assertTrue(QPStep(BACK, H, 1.0).prob.is_dcp(dpp=True))

    def test_linear_model_exact_in_one_step(self):
        out = qp_counterfactual([self.m], self.X, self.L, self.U, ctx_for(self.X), max_iter=3, eps0=1e-4, lam=0.0)
        self.assertTrue(out["found"].all(), out["status"])
        self.assertTrue((out["iters"] <= 1).all(), out["iters"])  # one QP + verification
        P = predict(self.m, out["cf"])
        self.assertTrue(((P >= self.L - 1e-6) & (P <= self.U + 1e-6)).all())

    def test_l1_optimality_against_reference_lp(self):
        import cvxpy as cp
        i = 0
        f0, J = jacobian(self.m, self.X[i:i + 1])
        d = cp.Variable(BACK)
        eps = 1e-4
        cp.Problem(cp.Minimize(cp.norm1(d)), [f0[0] + J[0] @ d >= self.L[i] + eps, f0[0] + J[0] @ d <= self.U[i] - eps,
                                              d >= -2 - self.X[i], d <= 3 - self.X[i]]).solve(solver=cp.CLARABEL)
        out = qp_counterfactual([self.m], self.X[i:i + 1], self.L[i:i + 1], self.U[i:i + 1], ctx_for(self.X), max_iter=3,
                                eps0=eps, lam=0.0)
        got = np.abs(out["cf"][0] - self.X[i]).sum()
        self.assertAlmostEqual(got, float(np.abs(d.value).sum()), places=3)

    def test_unreachable_is_reported(self):
        L, U = self.L.copy(), self.U.copy()
        L[0], U[0] = 100.0, 101.0  # far outside what a box-limited edit can reach
        out = qp_counterfactual([self.m], self.X, L, U, ctx_for(self.X), max_iter=3, lam=0.0)
        self.assertEqual(out["status"][0], "infeasible_local")
        self.assertFalse(out["found"][0])

    def test_immutable_mask_respected(self):
        imm = np.zeros(BACK, bool)
        imm[:BACK - 4] = True
        out = qp_counterfactual([self.m], self.X, self.L, self.U, ctx_for(self.X, imm), max_iter=3, lam=0.0)
        f = out["found"]
        self.assertTrue(f.any())
        self.assertTrue(np.allclose(out["cf"][f][:, :BACK - 4], self.X[f][:, :BACK - 4], atol=1e-6))

    def test_multi_model_constraints_hold_for_every_model(self):
        m2 = linear_model(5)
        P = np.maximum(predict(self.m, self.X), predict(m2, self.X))
        L, U = P + 0.05, P + 0.2
        out = qp_counterfactual([self.m, m2], self.X, L, U, ctx_for(self.X), max_iter=4, eps0=1e-4, lam=0.0)
        f = out["found"]
        self.assertTrue(f.any())
        for m in (self.m, m2):
            Q = predict(m, out["cf"][f])
            self.assertTrue(((Q >= L[f] - 1e-6) & (Q <= U[f] + 1e-6)).all())


class TestBaselines(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.Xtr = rng.uniform(0, 1, (500, BACK)).astype(np.float32)
        self.m = linear_model(3)
        self.X = rng.uniform(0, 1, (10, BACK)).astype(np.float32)
        P = predict(self.m, self.X)
        self.L, self.U = P + 0.03, P + 0.12

    def test_forecastcf_validity_is_on_the_counterfactual(self):
        out = forecastcf([self.m], self.X, self.L, self.U, ctx_for(self.Xtr), steps=500, lr=0.01)
        f = out["found"]
        self.assertTrue(f.any())
        P = predict(self.m, out["cf"][f])
        self.assertTrue(((P >= self.L[f]) & (P <= self.U[f])).all())
        self.assertFalse(np.allclose(out["cf"][f], self.X[f]))

    def test_basenn_and_baseshift_return_valid(self):
        ctx = ctx_for(self.Xtr)
        for fn in (basenn, baseshift):
            out = fn([self.m], self.X, self.L, self.U, ctx)
            f = out["found"]
            if f.any():
                P = predict(self.m, out["cf"][f])
                self.assertTrue(((P >= self.L[f] - 1e-6) & (P <= self.U[f] + 1e-6)).all(), fn.__name__)


class TestMetricsAndPipeline(unittest.TestCase):
    def test_train_and_evaluate_smoke(self):
        rng = np.random.default_rng(4)
        t = np.arange(3000)
        s = 0.5 + 0.3 * np.sin(t / 7.0) + 0.02 * rng.normal(size=t.size)
        d = make_splits([s], BACK, H)
        tr, va, te = d["train"], d["val"], d["test"]
        models = [train_forecaster(k, BACK, H, tr["X"], tr["Y"], va["X"], va["Y"], seed=i, epochs=3)[0]
                  for i, k in enumerate(["mlp", "dlinear", "mlp", "dlinear"])]
        P = predict(models[0], te["X"])
        L, U = np.quantile(P, 0.4, axis=0)[None].repeat(len(te["X"]), 0), np.quantile(P, 0.8, axis=0)[None].repeat(len(te["X"]), 0)
        idx = select_instances(models[0], te["X"], L, U, 20, 0)
        self.assertGreater(len(idx), 0)
        X, Lq, Uq = te["X"][idx], L[idx], U[idx]
        ctx = dict(fbox=(-0.3, 1.3), imm=np.zeros(BACK, bool), Xtrain=tr["X"])
        for fn, kw in ((qp_counterfactual, dict(max_iter=6)), (forecastcf, dict(steps=200))):
            out = fn([models[0], models[1]], X, Lq, Uq, ctx, **kw)
            r = evaluate(out, X, Lq, Uq, models, [0, 1], [2, 3], ctx)
            self.assertGreaterEqual(r["validity_opt"], 0.0)
            self.assertLessEqual(r["validity_opt"], 1.0)
            if out["found"].any():  # recomputed validity must agree with the method's own claim
                self.assertAlmostEqual(r["validity_opt"], float(out["found"].mean()), places=6)


if __name__ == "__main__":
    unittest.main()
