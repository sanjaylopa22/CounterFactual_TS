"""Small forecasters (GRU, MLP, DLinear) with a common (B, back) -> (B, horizon) interface, plus training and Jacobians."""
import copy

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)


class GRUF(nn.Module):
    def __init__(self, back, horizon, hidden=32):
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        o, _ = self.gru(x.unsqueeze(-1))
        return self.head(o[:, -1]) + x[:, -1:]  # residual on the last observed value


class MLPF(nn.Module):
    def __init__(self, back, horizon, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(back, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, horizon))

    def forward(self, x):
        return self.net(x) + x[:, -1:]


class DLinear(nn.Module):
    """Moving-average trend/seasonal split + two linear maps. Exactly linear in x (so the QP method is exact on it)."""

    def __init__(self, back, horizon, kernel=25):
        super().__init__()
        k = min(kernel, back if back % 2 == 1 else back - 1)
        self.k = max(k, 1)
        self.lin_t = nn.Linear(back, horizon)
        self.lin_s = nn.Linear(back, horizon)

    def forward(self, x):
        p = (self.k - 1) // 2
        xp = torch.cat([x[:, :1].repeat(1, p), x, x[:, -1:].repeat(1, p)], 1)
        trend = xp.unfold(1, self.k, 1).mean(-1)
        return self.lin_t(trend) + self.lin_s(x - trend)


from .models_extra import EXTRA_KINDS, train_doflow  # noqa: E402

KINDS = {"gru": GRUF, "mlp": MLPF, "dlinear": DLinear, **EXTRA_KINDS}


def train_forecaster(kind, back, horizon, Xtr, Ytr, Xva, Yva, seed=0, epochs=20, lr=1e-3, bs=256, patience=5,
                     verbose=False):
    if kind == "doflow":  # trained with conditional flow matching, not MSE
        return train_doflow(back, horizon, Xtr, Ytr, Xva, Yva, seed=seed, epochs=epochs, lr=lr, bs=bs,
                            patience=patience, verbose=verbose)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = KINDS[kind](back, horizon)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, Yt = torch.tensor(Xtr), torch.tensor(Ytr)
    Xv, Yv = torch.tensor(Xva[:20000]), torch.tensor(Yva[:20000])
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            loss = ((model(Xt[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(((model(Xv) - Yv) ** 2).mean())
        if verbose:
            print(f"  {kind} seed{seed} ep{ep} val_mse={v:.5f}")
        if v < best - 1e-7:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, best


@torch.no_grad()
def predict(model, X, bs=8192):
    X = np.asarray(X, np.float32)
    return np.concatenate([model(torch.tensor(X[i:i + bs])).numpy() for i in range(0, len(X), bs)]) if len(X) else \
        np.zeros((0, 1), np.float32)


def jacobian(model, X):
    """f(X) (B,h) and Jacobian df/dx (B,h,back), one backward pass per forecast step (instances are independent)."""
    x = torch.tensor(np.asarray(X, np.float32), requires_grad=True)
    y = model(x)
    h = y.shape[1]
    J = torch.stack([torch.autograd.grad(y[:, j].sum(), x, retain_graph=(j < h - 1))[0] for j in range(h)], 1)
    return y.detach().numpy().astype(np.float64), J.numpy().astype(np.float64)
