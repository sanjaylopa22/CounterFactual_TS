"""Dataset loaders and windowing (univariate setting, ForecastCF-style).

Seven datasets share one interface:
    series = load_series(name, root)          # list of 1-D float arrays
    d = make_splits(series, back, horizon)    # train/val/test windows, per-series train-only min-max scaling

Windows: X (N, back), Y (N, horizon), sid (N,) = index of the source series.
Split: each series is cut in time 60/20/20. A window's target lies fully inside its chunk;
its history may reach back into the previous chunk, so val/test windows only look at the past.
"""
import glob
import os

import numpy as np
import pandas as pd

# horizon/back for the first five follow the ForecastCF paper; electricity and sodra are my picks (edit freely).
CONFIG = {
    "cif2016":     dict(horizon=12, back=15),
    "nn5":         dict(horizon=56, back=70),
    "tourism":     dict(horizon=24, back=30),
    "m4_finance":  dict(horizon=18, back=27),
    "sp500":       dict(horizon=60, back=120),
    "electricity": dict(horizon=24, back=96),   # hourly; 4 days of history, 1 day ahead
    "sodra":       dict(horizon=12, back=36),   # 10-min data; 6 h of history, 2 h ahead
}
# Defaults that keep CPU runs short (max series used, max train windows used to fit models)
RUN_DEFAULTS = {
    "cif2016": dict(max_series=None), "nn5": dict(max_series=None), "tourism": dict(max_series=None),
    "m4_finance": dict(max_series=300), "sp500": dict(max_series=100),
    "electricity": dict(max_series=100), "sodra": dict(max_series=None),
}


def _find(root, pattern):
    hits = sorted(h for h in glob.glob(os.path.join(root, "**", pattern), recursive=True) if "__MACOSX" not in h)
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {root}")
    return hits[0]


def read_tsf(path):
    """Monash .tsf reader -> (attribute names, [(attribute values, 1-D float array)])."""
    attrs, out, in_data = [], [], False
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if not in_data:
                if line.lower().startswith("@data"):
                    in_data = True
                elif line.startswith("@attribute"):
                    attrs.append(line.split()[1])
            else:
                p = line.split(":")
                out.append((p[:-1], np.array([float(v) if v != "?" else np.nan for v in p[-1].split(",")])))
    return attrs, out


def _clean(v, trim_zeros=False):
    v = np.asarray(v, float)
    good = np.flatnonzero(~np.isnan(v))
    if good.size == 0:
        return v[:0]
    v = pd.Series(v[good[0]:]).ffill().to_numpy()
    if trim_zeros:
        nz = np.flatnonzero(v != 0)
        v = v[nz[0]:] if nz.size else v[:0]
    return v


def load_series(name, root, sodra_file=None, sodra_target=None, m4_include_test=True):
    """Return a list of 1-D arrays (raw units). `root` is searched recursively for the data files."""
    if name == "cif2016":
        attrs, rows = read_tsf(_find(root, "cif_2016_dataset.tsf"))
        i = attrs.index("horizon")
        return [v for a, v in rows if int(a[i]) == 12]  # the 57 series with horizon 12 (as in ForecastCF)
    if name == "nn5":
        return [v for _, v in read_tsf(_find(root, "nn5_daily_dataset_without_missing_values.tsf"))[1]]
    if name == "tourism":
        return [v for _, v in read_tsf(_find(root, "tourism_monthly_dataset.tsf"))[1]]
    if name == "sp500":
        df = pd.read_csv(_find(root, "all_stocks_5yr.csv"))
        full = df.groupby("Name")["date"].count().eq(1259)
        df = df[df["Name"].isin(full[full].index)]
        bad = set(df.loc[df["open"].isna(), "Name"])
        wide = df[~df["Name"].isin(bad)].pivot(index="date", columns="Name", values="open").sort_index()
        return [wide[c].to_numpy(float) for c in wide.columns]  # 468 series of 'open' prices
    if name == "m4_finance":
        info = pd.read_csv(_find(root, "M4-info.csv"))
        ids = set(info.loc[(info["SP"] == "Monthly") & (info["category"] == "Finance"), "M4id"])
        tr = pd.read_csv(_find(root, "Monthly-train.csv"), index_col=0)
        te = pd.read_csv(_find(root, "Monthly-test.csv"), index_col=0)
        out = []
        for sid in tr.index:
            if sid in ids:
                v = tr.loc[sid].dropna().to_numpy(float)
                if m4_include_test:
                    v = np.concatenate([v, te.loc[sid].dropna().to_numpy(float)])
                out.append(v)
        return out
    if name == "electricity":
        # Option A: Monash archive file (hourly preferred); Option B: UCI LD2011_2014.txt (15-min kW, resampled to hourly)
        for pat in ("electricity_hourly_dataset.tsf", "electricity_*dataset*.tsf"):
            try:
                rows = read_tsf(_find(root, pat))[1]
                return [s for s in (_clean(v, True) for _, v in rows) if len(s) > 0]
            except FileNotFoundError:
                continue
        try:  # Option C: Time-Series-Library style electricity.csv (date column + one hourly column per client)
            csv = _find(root, "electricity.csv")
            df = pd.read_csv(csv)
            df = df.drop(columns=[c for c in df.columns if str(c).lower() in ("date", "time", "timestamp")])
            df = df.apply(pd.to_numeric, errors="coerce")
            out = [s for s in (_clean(df[c].to_numpy(float), True) for c in df.columns) if len(s) > 0]
            print(f"[electricity] electricity.csv: {len(out)} series, {len(df)} rows each (hourly)")
            return out
        except FileNotFoundError:
            pass
        path = _find(root, "LD2011_2014.txt")
        df = pd.read_csv(path, sep=";", decimal=",", index_col=0, parse_dates=True)
        df = df.resample("1h").sum()
        return [s for s in (_clean(df[c].to_numpy(), True) for c in df.columns) if len(s) > 0]
    if name == "sodra":
        path = sodra_file or _find(root, "*sodra*.xlsx")
        df = pd.read_excel(path, sheet_name=0, engine="openpyxl")
        col = sodra_target or df.columns[-1]  # same convention as LSTM_counterfactual.py: target = last column
        if col not in df.columns:
            raise KeyError(f"--sodra-target {col!r} not in columns: {list(df.columns)}")
        print(f"[sodra] target column = {col!r} ({len(df)} rows). CHECK this is the Kappa number.")
        s = pd.to_numeric(df[col], errors="coerce").interpolate(limit_direction="both").to_numpy(float)
        return [s]
    raise ValueError(f"unknown dataset {name}")


def make_splits(series, back, horizon, fractions=(0.6, 0.2), stride=1, max_series=None, seed=0):
    """Per-series temporal split, train-only min-max scaling, sliding windows.

    Returns {train,val,test: dict(X,Y,sid)} and `scales` (len(series), 2) = (min, range) per original series
    (NaN for series that were skipped because they are too short or not selected)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(series))
    if max_series and len(series) > max_series:
        idx = np.sort(rng.choice(idx, max_series, replace=False))
    res = {s: dict(X=[], Y=[], sid=[]) for s in ("train", "val", "test")}
    scales = np.full((len(series), 2), np.nan)
    for k in idx:
        v = np.asarray(series[k], float)
        n = len(v)
        a, b = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
        if a < back + horizon + 1 or (n - b) < horizon + 1:
            continue
        mn, mx = float(np.min(v[:a])), float(np.max(v[:a]))
        sc = (mx - mn) or 1.0
        scales[k] = (mn, sc)
        s = (v - mn) / sc
        for split, (lo, hi) in {"train": (0, a), "val": (a, b), "test": (b, n)}.items():
            for t in range(max(lo, back), hi - horizon + 1, stride):
                res[split]["X"].append(s[t - back:t])
                res[split]["Y"].append(s[t:t + horizon])
                res[split]["sid"].append(k)
    for split in ("train", "val", "test"):
        d = res[split]
        d["X"] = np.asarray(d["X"], np.float32).reshape(-1, back)
        d["Y"] = np.asarray(d["Y"], np.float32).reshape(-1, horizon)
        d["sid"] = np.asarray(d["sid"], int)
    res["scales"] = scales
    return res


def subsample(d, n, seed=0):
    """Random subset of at most n windows from a split dict."""
    if n is None or len(d["X"]) <= n:
        return d
    i = np.sort(np.random.default_rng(seed).choice(len(d["X"]), n, replace=False))
    return {k: v[i] for k, v in d.items()}
