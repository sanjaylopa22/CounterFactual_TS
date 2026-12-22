"""Tests for PatchTST / TiDE / TSMixer / TFT-lite / DoFlow-lite on synthetic data (about 1 min):
    python -m unittest tests.test_extra_models -v     (run from the package root)"""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cfts.methods import qp_counterfactual  # noqa: E402
from cfts.models import KINDS, jacobian, predict, train_forecaster  # noqa: E402

BACK, H = 24, 6
ARCHS = ["patchtst", "tide", "tsmixer", "tft", "doflow"]


def data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 400, n)[:, None] + np.arange(BACK + H)[None]
    s = (0.5 + 0.3 * np.sin(2 * np.pi * t / 12) + 0.05 * rng.normal(size=t.shape)).astype(np.float32)
    return s[:, :BACK], s[:, BACK:]


class TestExtraModels(unittest.TestCase):
    def test_shapes_grads_and_jacobian(self):
        X, _ = data(8)
        for k in ARCHS:
            torch.manual_seed(0)
            m = KINDS[k](BACK, H).eval()
            y = m(torch.tensor(X))
            self.assertEqual(tuple(y.shape), (8, H), k)
            y2, J = jacobian(m, X)
            self.assertEqual(J.shape, (8, H, BACK), k)
            self.assertTrue(np.isfinite(J).all() and np.isfinite(y2).all(), k)
            self.assertGreater(np.abs(J).max(), 0, k)

    def test_last_value_is_added_back(self):
        # shifting the whole window shifts the forecast by the same amount at init for the centred models
        X, _ = data(4)
        for k in ARCHS:
            torch.manual_seed(1)
            m = KINDS[k](BACK, H).eval()
            with torch.no_grad():
                d = (m(torch.tensor(X + 5.0)) - m(torch.tensor(X))).numpy()
            np.testing.assert_allclose(d, 5.0, atol=2e-3, err_msg=k)

    def test_training_beats_naive_and_is_deterministic(self):
        Xtr, Ytr = data(2500, 0)
        Xva, Yva = data(500, 1)
        naive = float(((Xva[:, -1:] - Yva) ** 2).mean())
        for k in ARCHS:
            m, v = train_forecaster(k, BACK, H, Xtr, Ytr, Xva, Yva, seed=0, epochs=6 if k != "doflow" else 12)
            mse = float(((predict(m, Xva) - Yva) ** 2).mean())
            self.assertLess(mse, naive, f"{k}: {mse:.4f} vs naive {naive:.4f}")
            np.testing.assert_allclose(predict(m, Xva[:20]), predict(m, Xva[:20]), err_msg=k)  # deterministic decode

    def test_qp_on_a_new_architecture(self):
        Xtr, Ytr = data(2500, 0)
        Xva, Yva = data(500, 1)
        m, _ = train_forecaster("patchtst", BACK, H, Xtr, Ytr, Xva, Yva, seed=0, epochs=5)
        X = Xva[:10]
        P = predict(m, X)
        L, U = P.min(1, keepdims=True) - 0.05 + 0 * P, P.max(1, keepdims=True) + 0.05 + 0 * P
        L, U = (P - 0.15).astype(np.float32), (P - 0.05).astype(np.float32)  # push forecast down by >= 0.05
        ctx = dict(fbox=(-1.0, 2.0), imm=np.zeros(BACK, bool), Xtrain=Xtr)
        out = qp_counterfactual([m], X, L, U, ctx, max_iter=8, eps0=0.005)
        ok = ((predict(m, out["cf"]) >= L - 1e-6) & (predict(m, out["cf"]) <= U + 1e-6)).all(1)
        self.assertTrue(out["found"].any())
        self.assertTrue(ok[out["found"].astype(bool)].all())


if __name__ == "__main__":
    unittest.main()
