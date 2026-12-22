"""Five more forecasters with the common interface (B, back) -> (B, horizon): PatchTST, TiDE, TSMixer, TFT, DoFlow.

All are small, self-contained PyTorch re-implementations of the *univariate* versions (no covariates, no DAG, no extra
packages), differentiable end to end, so that Jacobians (QP method) and gradients (ForecastCF) work on them too.
Every model works on the window centred on its last value (x - x[-1]) and adds that value back; this is the same
residual trick the GRU/MLP use and plays the role of the instance normalisation in the original papers.

Deviations from the papers (say so in the manuscript):
  PatchTST  channel-independent, patch length ~back/4 (max 16), stride patch/2, 2 layers, d=32, no RevIN scale.
  TiDE      encoder/decoder of residual MLP blocks + temporal decoder + lookback skip; no covariates, so the feature
            projection is omitted.
  TSMixer   time-mixing and feature-mixing blocks as in the paper; with one channel the feature mixing acts on that
            single channel (ff=64), i.e. the univariate "TSMixer" of the paper.
  TFT       "TFT-lite": GRNs, LSTM encoder-decoder, gating, causal interpretable multi-head attention, position-wise GRN;
            no static/known/observed covariates (the 'known future input' is a learned step-index embedding), so the
            variable-selection networks reduce to one GRN; point output (MSE) instead of quantiles.
  DoFlow    "DoFlow-lite": the univariate special case of Wu, Xie and Qiu (ICLR 2026): an LSTM summarises the history,
            a conditional flow (velocity MLP) with a linear (rectified) path is trained with conditional flow matching
            on the horizon steps, teacher-forced; forecasting is autoregressive. There is no causal DAG with one series
            (no parents), so no interventional/counterfactual-on-DAG part is used. Forecasts are decoded at base value
            z=0 with 4 Euler steps, which is the flow's median forecast (1-D monotone map); that makes the forecast
            deterministic and differentiable. 1 LSTM layer, hidden 32 (the paper uses 3 layers, hidden 15, odeint).
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- PatchTST
class PatchTST(nn.Module):
    def __init__(self, back, horizon, d=32, heads=4, layers=2, patch=None, stride=None, dropout=0.1):
        super().__init__()
        self.patch = patch or min(16, max(4, back // 4))
        self.stride = stride or max(1, self.patch // 2)
        self.pad = self.stride
        n = (back + self.pad - self.patch) // self.stride + 1
        self.embed = nn.Linear(self.patch, d)
        self.pos = nn.Parameter(torch.randn(1, n, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(n * d, horizon)

    def forward(self, x):
        last = x[:, -1:]
        xc = F.pad(x - last, (0, self.pad))  # replicate-last padding == zero padding after centring
        p = xc.unfold(1, self.patch, self.stride)
        h = self.enc(self.embed(p) + self.pos)
        return self.head(h.flatten(1)) + last


# ---------------------------------------------------------------- TiDE
class _Res(nn.Module):
    def __init__(self, din, dh, dout, dropout=0.1, ln=True):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(din, dh), nn.ReLU(), nn.Linear(dh, dout), nn.Dropout(dropout))
        self.skip = nn.Linear(din, dout)
        self.ln = nn.LayerNorm(dout) if ln else nn.Identity()

    def forward(self, x):
        return self.ln(self.f(x) + self.skip(x))


class TiDE(nn.Module):
    def __init__(self, back, horizon, hidden=64, dec_dim=8, enc_layers=2, dec_layers=2, dropout=0.1):
        super().__init__()
        self.horizon, self.dec_dim = horizon, dec_dim
        self.enc = nn.Sequential(_Res(back, hidden, hidden, dropout),
                                 *[_Res(hidden, hidden, hidden, dropout) for _ in range(enc_layers - 1)])
        self.dec = nn.Sequential(*[_Res(hidden, hidden, hidden, dropout) for _ in range(dec_layers - 1)],
                                 _Res(hidden, hidden, horizon * dec_dim, dropout))
        self.tdec = _Res(dec_dim, hidden, 1, dropout, ln=False)
        self.lookback_skip = nn.Linear(back, horizon)

    def forward(self, x):
        last = x[:, -1:]
        xc = x - last
        d = self.dec(self.enc(xc)).view(-1, self.horizon, self.dec_dim)
        return self.tdec(d).squeeze(-1) + self.lookback_skip(xc) + last


# ---------------------------------------------------------------- TSMixer
class _TSBlock(nn.Module):
    def __init__(self, L, C, ff, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm([L, C]), nn.LayerNorm([L, C])
        self.t = nn.Linear(L, L)
        self.f = nn.Sequential(nn.Linear(C, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, C))
        self.dp = nn.Dropout(dropout)

    def forward(self, x):  # (B, L, C)
        y = self.dp(F.relu(self.t(self.n1(x).transpose(1, 2)))).transpose(1, 2)
        x = x + y
        return x + self.dp(self.f(self.n2(x)))


class TSMixer(nn.Module):
    def __init__(self, back, horizon, blocks=2, ff=64, dropout=0.1):
        super().__init__()
        self.blocks = nn.Sequential(*[_TSBlock(back, 1, ff, dropout) for _ in range(blocks)])
        self.proj = nn.Linear(back, horizon)

    def forward(self, x):
        last = x[:, -1:]
        h = self.blocks((x - last).unsqueeze(-1))
        return self.proj(h.squeeze(-1)) + last


# ---------------------------------------------------------------- TFT-lite
class _GRN(nn.Module):
    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.l1, self.l2, self.glu = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 2 * d)
        self.ln, self.dp = nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.glu(self.dp(self.l2(F.elu(self.l1(x))))).chunk(2, -1)
        return self.ln(x + a * torch.sigmoid(b))


class _GateAddNorm(nn.Module):
    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.glu, self.ln, self.dp = nn.Linear(d, 2 * d), nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, x, skip):
        a, b = self.glu(self.dp(x)).chunk(2, -1)
        return self.ln(skip + a * torch.sigmoid(b))


class _InterpMHA(nn.Module):
    """TFT's interpretable multi-head attention: one value projection shared by all heads, heads averaged."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q, self.k = nn.Linear(d, heads * self.dk), nn.Linear(d, heads * self.dk)
        self.v, self.o = nn.Linear(d, self.dk), nn.Linear(self.dk, d)

    def forward(self, q, kv, mask):
        B, Lq, _ = q.shape
        Q, K = self.q(q).view(B, Lq, self.h, self.dk), self.k(kv).view(B, kv.shape[1], self.h, self.dk)
        s = torch.einsum("bqhd,bkhd->bhqk", Q, K) / math.sqrt(self.dk)
        a = torch.softmax(s.masked_fill(mask, float("-inf")), -1).mean(1)
        return self.o(a @ self.v(kv))


class TFT(nn.Module):
    def __init__(self, back, horizon, d=32, heads=4, dropout=0.1):
        super().__init__()
        self.back, self.horizon = back, horizon
        self.inp, self.vsn = nn.Linear(1, d), _GRN(d, dropout)
        self.fut_emb, self.fut_grn = nn.Embedding(horizon, d), _GRN(d, dropout)
        self.enc, self.dec = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True)
        self.gan1, self.enrich = _GateAddNorm(d, dropout), _GRN(d, dropout)
        self.attn, self.gan2 = _InterpMHA(d, heads), _GateAddNorm(d, dropout)
        self.pw, self.gan3 = _GRN(d, dropout), _GateAddNorm(d, dropout)
        self.out = nn.Linear(d, 1)
        L = back + horizon
        self.register_buffer("mask", torch.arange(L)[None, :] > (back + torch.arange(horizon))[:, None])

    def forward(self, x):
        B = x.shape[0]
        last = x[:, -1:]
        pe = self.vsn(self.inp((x - last).unsqueeze(-1)))
        fe = self.fut_grn(self.fut_emb.weight)[None].expand(B, -1, -1)
        he, st = self.enc(pe)
        hd, _ = self.dec(fe, st)
        t = self.gan1(torch.cat([he, hd], 1), torch.cat([pe, fe], 1))
        t_dec = t[:, self.back:]
        e = self.enrich(t)
        a = self.gan2(self.attn(e[:, self.back:], e, self.mask), e[:, self.back:])
        o = self.gan3(self.pw(a), t_dec)
        return self.out(o).squeeze(-1) + last


# ---------------------------------------------------------------- DoFlow-lite
class DoFlow(nn.Module):
    def __init__(self, back, horizon, hidden=32, vh=64, steps=4):
        super().__init__()
        self.back, self.horizon, self.K = back, horizon, steps
        self.rnn = nn.LSTM(1, hidden, batch_first=True)
        self.v = nn.Sequential(nn.Linear(hidden + 2, vh), nn.ReLU(), nn.Linear(vh, vh), nn.ReLU(), nn.Linear(vh, 1))
        self.register_buffer("sigma", torch.ones(()))

    def velocity(self, xs, s, h):
        return self.v(torch.cat([xs, s, h], -1))

    def decode(self, z, h):
        """Reverse process: integrate the velocity field from s=1 (base sample z) to s=0 (data), Euler steps."""
        x = z
        for k in range(self.K):
            x = x - self.velocity(x, torch.full_like(x, 1.0 - k / self.K), h) / self.K
        return x

    def forward(self, x, z=None):
        B = x.shape[0]
        last = x[:, -1:]
        out, state = self.rnn(((x - last) / self.sigma).unsqueeze(-1))
        h, ys = out[:, -1], []
        for t in range(self.horizon):
            y = self.decode(torch.zeros(B, 1) if z is None else z[:, t:t + 1], h)
            ys.append(y)
            out, state = self.rnn(y.unsqueeze(1), state)  # autoregressive: the generated value updates the state
            h = out[:, -1]
        return torch.cat(ys, 1) * self.sigma + last

    def cfm_loss(self, X, Y, gen=None):
        """Teacher-forced conditional flow matching on all horizon steps (linear path, target velocity z - u)."""
        last = X[:, -1:]
        xc, yc = (X - last) / self.sigma, (Y - last) / self.sigma
        out, _ = self.rnn(torch.cat([xc, yc[:, :-1]], 1).unsqueeze(-1))
        hs = out[:, self.back - 1:]
        u = yc.unsqueeze(-1)
        z = torch.randn(u.shape, generator=gen)
        s = torch.rand(u.shape, generator=gen)
        return ((self.velocity((1 - s) * u + s * z, s, hs) - (z - u)) ** 2).mean()


def train_doflow(back, horizon, Xtr, Ytr, Xva, Yva, seed=0, epochs=20, lr=1e-3, bs=256, patience=5, verbose=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DoFlow(back, horizon)
    Xt, Yt = torch.tensor(Xtr), torch.tensor(Ytr)
    model.sigma.fill_(max(float((Yt - Xt[:, -1:]).std()), 1e-3))
    Xv, Yv = torch.tensor(Xva[:5000]), torch.tensor(Yva[:5000])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            loss = model.cfm_loss(Xt[b], Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            g = torch.Generator().manual_seed(123)  # same (s, z) draws every epoch -> comparable validation loss
            v = float(model.cfm_loss(Xv, Yv, g))
        if verbose:
            print(f"  doflow seed{seed} ep{ep} val_cfm={v:.5f}")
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
    with torch.no_grad():  # reported "val_mse" = MSE of the z=0 forecast on <=2000 validation windows (comparable to the others)
        vm = float(((model(Xv[:2000]) - Yv[:2000]) ** 2).mean())
    return model, vm


EXTRA_KINDS = {"patchtst": PatchTST, "tide": TiDE, "tsmixer": TSMixer, "tft": TFT, "doflow": DoFlow}
