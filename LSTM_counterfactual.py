"""Gradient-based counterfactual (ForecastCF-style) for a multivariate LSTM forecaster of the
Kappa number (Sodra case study, Appendix J).

Fixes relative to the earlier script:
  * chronological 60/20/20 split; windows are built inside each segment (no overlap between
    train, validation and test);
  * scalers are fitted on the training rows only;
  * the target is NOT clipped and the output layer is linear, so the model can forecast outside
    the operating band [18, 25]; the band is applied as a check in scaled units;
  * the counterfactual loss uses the band midpoint in SCALED units;
  * the stopping test is made BEFORE each update, and the reported forecast is the forecast of the
    counterfactual window;
  * early stopping on the validation loss.

Usage:
  python LSTM_counterfactual.py --file dataset-sodra2.xlsx
  python LSTM_counterfactual.py --file dataset-sodra2.xlsx --window 3 --features 0 1 2
"""
import argparse
import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset


# ----------------------------------------------------------------------------- data
def load_excel_data(path):
    data = pd.read_excel(path)
    if data.empty:
        raise ValueError("The Excel file is empty")
    print("Data loaded. Shape:", data.shape)
    n_missing = int(data.isnull().any(axis=1).sum())
    data = data.dropna().reset_index(drop=True)
    print(f"Rows with missing values dropped: {n_missing}; rows kept: {len(data)}")
    return data


def make_windows(X, y, T):
    """X: (n, F) scaled features, y: (n,) scaled target. The window X[i:i+T] predicts y[i+T]."""
    xs, ys = [], []
    for i in range(len(X) - T):
        xs.append(X[i:i + T])
        ys.append(y[i + T])
    if not xs:
        raise ValueError("Segment shorter than the window length")
    return (np.asarray(xs, dtype=np.float32),
            np.asarray(ys, dtype=np.float32).reshape(-1, 1))


# ----------------------------------------------------------------------------- model
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, output_size=1, dropout=0.2):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size // 2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size // 2, output_size)  # linear output: no sigmoid

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.drop1(x)
        x, _ = self.lstm2(x)
        x = self.drop2(x[:, -1, :])
        return self.linear(x)


def evaluate(model, loader, criterion):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for bx, by in loader:
            total += criterion(model(bx), by).item() * len(bx)
            n += len(bx)
    return total / n


def train_model(model, train_loader, val_loader, epochs, patience, lr):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, wait = float("inf"), copy.deepcopy(model.state_dict()), 0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total += loss.item()
        val = evaluate(model, val_loader, criterion)
        if val < best:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if (epoch + 1) % 10 == 0 or wait == 0 and epoch == 0:
            print(f"Epoch {epoch + 1}/{epochs}  train {total / len(train_loader):.5f}  val {val:.5f}")
        if wait >= patience:
            print(f"Early stopping at epoch {epoch + 1} (best val {best:.5f})")
            break
    model.load_state_dict(best_state)
    return model


# ----------------------------------------------------------------------------- counterfactual
def forecast_cf(model, x0, lo, hi, lr=0.01, steps=300, lam=0.1):
    """Adam on the input. Loss = (forecast - band midpoint)^2 + lam * mean((x_cf - x0)^2),
    all in scaled units. Stops at the first iterate whose forecast lies in [lo, hi]
    (checked before each update). Coordinates are kept inside [min(0, x0), max(1, x0)], i.e. the
    training range, widened only where the original window already lies outside it.
    Returns (counterfactual, its forecast, success, number of updates)."""
    model.eval()
    mid = 0.5 * (lo + hi)
    box_lo = torch.minimum(x0, torch.zeros_like(x0))
    box_hi = torch.maximum(x0, torch.ones_like(x0))
    cf = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([cf], lr=lr)
    used = 0
    for _ in range(steps):
        pred = model(cf)[0, 0]
        if lo <= pred.item() <= hi:
            break
        opt.zero_grad()
        loss = (pred - mid) ** 2 + lam * ((cf - x0) ** 2).mean()
        loss.backward()
        opt.step()
        used += 1
        with torch.no_grad():
            cf.copy_(torch.max(torch.min(cf, box_hi), box_lo))
    with torch.no_grad():
        final = model(cf)[0, 0].item()
    return cf.detach(), final, bool(lo <= final <= hi), used


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="dataset-sodra2.xlsx")
    ap.add_argument("--time-steps", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--band-lo", type=float, default=18.0)
    ap.add_argument("--band-hi", type=float, default=25.0)
    ap.add_argument("--cf-lr", type=float, default=0.01)
    ap.add_argument("--cf-steps", type=int, default=300)
    ap.add_argument("--cf-lambda", type=float, default=0.1)
    ap.add_argument("--window", type=int, default=0,
                    help="index among the test windows whose forecast is outside the band")
    ap.add_argument("--features", type=int, nargs="+", default=[0, 1, 2],
                    help="feature indices to report and plot")
    ap.add_argument("--n-summary", type=int, default=100,
                    help="number of out-of-band test windows for the summary statistics")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    T = args.time_steps

    data = load_excel_data(args.file)
    if data.shape[1] < 3:
        raise ValueError("Expected the process variables followed by the target in the last column")
    target_name = data.columns[-1]
    feat_names = list(data.columns[:-1])
    F = len(feat_names)
    print(f"{F} input variables; target column: {target_name}")

    # chronological 60/20/20 split of the rows; scalers are fitted on the training rows only
    n = len(data)
    n_tr, n_va = int(0.6 * n), int(0.2 * n)
    seg = {"train": slice(0, n_tr), "val": slice(n_tr, n_tr + n_va), "test": slice(n_tr + n_va, n)}
    Xraw = data.iloc[:, :-1].to_numpy(dtype=float)
    yraw = data.iloc[:, -1].to_numpy(dtype=float).reshape(-1, 1)
    fscaler = MinMaxScaler().fit(Xraw[seg["train"]])
    tscaler = MinMaxScaler().fit(yraw[seg["train"]])
    Xs, ys = fscaler.transform(Xraw), tscaler.transform(yraw)[:, 0]

    win = {k: make_windows(Xs[s], ys[s], T) for k, s in seg.items()}
    loaders = {k: DataLoader(TensorDataset(torch.from_numpy(a), torch.from_numpy(b)),
                             batch_size=args.batch_size, shuffle=(k == "train"))
               for k, (a, b) in win.items()}
    print({k: len(v[0]) for k, v in win.items()}, "windows (train/val/test)")

    model = LSTMModel(F)
    model = train_model(model, loaders["train"], loaders["val"], args.epochs, args.patience, args.lr)
    crit = nn.MSELoss()
    print(f"Test MSE (scaled units): {evaluate(model, loaders['test'], crit):.5f}")

    # operating band in scaled units
    lo = float(tscaler.transform([[args.band_lo]])[0, 0])
    hi = float(tscaler.transform([[args.band_hi]])[0, 0])
    Xte, yte = win["test"]
    model.eval()
    with torch.no_grad():
        pte = model(torch.from_numpy(Xte)).numpy()[:, 0]
    outside = np.where((pte < lo) | (pte > hi))[0]
    print(f"Band [{args.band_lo}, {args.band_hi}] = [{lo:.3f}, {hi:.3f}] scaled; "
          f"{len(outside)} of {len(Xte)} test windows have a forecast outside it")
    if len(outside) == 0:
        raise SystemExit("No test window with a forecast outside the band. "
                         "Use a narrower band (--band-lo/--band-hi) to obtain explained windows.")

    # ---- summary over several out-of-band test windows
    k_sum = min(args.n_summary, len(outside))
    ok, l1, share = 0, [], []
    for j in outside[:k_sum]:
        x0 = torch.from_numpy(Xte[j:j + 1])
        cf, _, success, _ = forecast_cf(model, x0, lo, hi, args.cf_lr, args.cf_steps, args.cf_lambda)
        ok += success
        d = (cf - x0).numpy()
        l1.append(np.abs(d).mean())
        share.append((np.abs(d) > 1e-3).mean())
    print(f"\nSummary over {k_sum} out-of-band test windows: valid {ok / k_sum:.2f}, "
          f"mean |edit| (scaled) {np.mean(l1):.4f}, share of entries edited {np.mean(share):.3f}")

    # ---- one explained window
    if not 0 <= args.window < len(outside):
        raise SystemExit(f"--window must be in [0, {len(outside) - 1}]")
    idx = int(outside[args.window])
    x0 = torch.from_numpy(Xte[idx:idx + 1])
    cf, pred_cf, success, used = forecast_cf(model, x0, lo, hi, args.cf_lr, args.cf_steps, args.cf_lambda)
    inv = lambda v: float(tscaler.inverse_transform([[v]])[0, 0])
    print(f"\nWindow {idx} (test index): forecast {inv(pte[idx]):.2f} -> {inv(pred_cf):.2f} "
          f"(band [{args.band_lo}, {args.band_hi}]), valid={success}, updates={used}")

    orig = fscaler.inverse_transform(x0.numpy().reshape(-1, F)).reshape(T, F)
    cfo = fscaler.inverse_transform(cf.numpy().reshape(-1, F)).reshape(T, F)
    rows = []
    print("\nFeature adjustments at the last time step:")
    for i in args.features:
        if not 0 <= i < F:
            print(f"  skipped index {i} (valid range 0..{F - 1})")
            continue
        a, b = orig[-1, i], cfo[-1, i]
        pct = 100.0 * (b - a) / abs(a) if a != 0 else float("nan")
        rows.append({"index": i, "feature": feat_names[i], "original": a, "adjusted": b,
                     "change": b - a, "percent": pct})
        print(f"  {feat_names[i]}: {a:.4f} -> {b:.4f} (change {b - a:+.4f}, {pct:+.2f} %)")
    pd.DataFrame(rows).to_csv("counterfactual_adjustments_table.csv", index=False)

    feats = [i for i in args.features if 0 <= i < F]
    fig, axes = plt.subplots(1, len(feats), figsize=(4.2 * len(feats), 3.4), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, feats):
        ax.plot(orig[:, i], "--o", ms=3, color="0.4", label="Original")
        ax.plot(cfo[:, i], "-s", ms=3, color="tab:blue", label="Counterfactual")
        ax.set_title(feat_names[i], fontsize=10)
        ax.set_xlabel("Time step")
        ax.grid(True, ls="--", alpha=0.5)
    axes[0].set_ylabel("Value (original units)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("counterfactual_adjustments_forecastCF.png", dpi=300)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
