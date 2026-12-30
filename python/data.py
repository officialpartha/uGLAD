"""Datasets for muGLAD benchmarking: synthetic vibration, NAB real sensors, UCI AI4I."""
import io
import json
import os
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from uglad import window_features

CACHE = os.path.join(os.path.dirname(__file__), "..", "results", "cache")
os.makedirs(CACHE, exist_ok=True)


def _cache_get(name, url):
    p = os.path.join(CACHE, name)
    if not os.path.exists(p):
        urllib.request.urlretrieve(url, p)
    return p


# ------------------------------------------------------------------ synthetic vibration
def synth_vibration(n_train=2000, n_test_normal=1200, per_fault=120, seed=0):
    """Rotating machine: shaft 1x/2x/3x harmonics + noise. Faults: bearing, imbalance,
    misalignment, looseness, each at 2 severities. One-class: train = normal only."""
    fs, w = 2000, 512
    hop = 256
    rng = np.random.default_rng(seed)
    t = np.arange(w) / fs
    fr = 25.0                                            # shaft frequency Hz

    def normal_win():
        ph = rng.uniform(0, 2 * np.pi, 3)
        a = 1.0 + rng.normal(0, 0.1)
        x = a * (0.8 * np.sin(2 * np.pi * fr * t + ph[0])
                 + 0.35 * np.sin(2 * np.pi * 2 * fr * t + ph[1])
                 + 0.2 * np.sin(2 * np.pi * 3 * fr * t + ph[2]))
        return x + rng.normal(0, 0.15, w)

    def fault_win(kind, sev):
        x = normal_win()
        ph = rng.uniform(0, 2 * np.pi)
        if kind == "bearing":
            tau = 0.012                                   # ring decay s
            fbpfo, fres = 87.0, 700.0                    # fault pass + resonance Hz
            period = 1 / fbpfo
            k0 = rng.uniform(0, period)
            for t0 in np.arange(k0, w / fs, period):
                m = t >= t0
                x[m] += sev * np.exp(-(t[m] - t0) / tau) * np.sin(2 * np.pi * fres * (t[m] - t0) + ph)
        elif kind == "imbalance":
            x += sev * 1.2 * np.sin(2 * np.pi * fr * t + ph)
        elif kind == "misalign":
            x += sev * 1.0 * np.sin(2 * np.pi * 2 * fr * t + ph)
        elif kind == "looseness":
            x += sev * 0.8 * np.sin(2 * np.pi * fr / 2 * t + ph)
        return x + rng.normal(0, 0.15, w)

    # build feature matrices
    def build(n, fn):
        outs = np.empty((n, 16))
        for i in range(n):
            outs[i] = window_features(fn(), fs, n_bands=10, fmax=1000)
        return outs

    X_train = build(n_train, normal_win)
    Xs_n = build(n_test_normal, normal_win)
    faults = [("bearing", 0.5), ("bearing", 1.5), ("imbalance", 0.3), ("imbalance", 0.8),
              ("misalign", 0.3), ("misalign", 0.8), ("looseness", 0.4), ("looseness", 1.0)]
    Xf = np.vstack([build(per_fault, lambda k=k, s=s: fault_win(k, s)) for k, s in faults])
    X_test = np.vstack([Xs_n, Xf])
    y_test = np.r_[np.zeros(len(Xs_n), int), np.ones(len(Xf), int)]
    meta = {"faults": [f"{k}@{s}" for k, s in faults], "fs": fs, "w": w, "d": 16}
    return X_train, X_test, y_test, meta


def synth_drift_stream(seed=0):
    """Normal regime shifts (shaft 25->31 Hz, +40% amplitude). Returns fit normals,
    pre-drift test, post-drift adaptation stream, post-drift test (normal+fault)."""
    fs, w = 2000, 512
    rng = np.random.default_rng(seed)

    def normal_win(fr, amp):
        t = np.arange(w) / fs
        ph = rng.uniform(0, 2 * np.pi, 3)
        a = amp * (1 + rng.normal(0, 0.1))
        x = a * (0.8 * np.sin(2 * np.pi * fr * t + ph[0])
                 + 0.35 * np.sin(2 * np.pi * 2 * fr * t + ph[1])
                 + 0.2 * np.sin(2 * np.pi * 3 * fr * t + ph[2]))
        return x + rng.normal(0, 0.15, w)

    def bearing_win(fr, amp, sev=1.0):
        x = normal_win(fr, amp)
        t = np.arange(w) / fs
        tau, fbpfo, fres = 0.012, 87.0, 700.0
        for t0 in np.arange(rng.uniform(0, 1 / fbpfo), w / fs, 1 / fbpfo):
            m = t >= t0
            x[m] += sev * np.exp(-(t[m] - t0) / tau) * np.sin(2 * np.pi * fres * (t[m] - t0))
        return x + rng.normal(0, 0.15, w)

    def build(n, fn):
        return np.array([window_features(fn(), fs, n_bands=10, fmax=1000) for _ in range(n)])

    X_fit = build(1500, lambda: normal_win(25, 1.0))
    X_pre_n = build(600, lambda: normal_win(25, 1.0))
    X_pre_a = build(300, lambda: bearing_win(25, 1.0, 1.0))
    X_adapt = build(800, lambda: normal_win(31, 1.4))       # post-drift normals (stream)
    X_post_n = build(600, lambda: normal_win(31, 1.4))
    X_post_a = build(300, lambda: bearing_win(31, 1.4, 1.0))
    return (X_fit,
            (X_pre_n, np.zeros(len(X_pre_n), int)), (X_pre_a, np.ones(len(X_pre_a), int)),
            X_adapt,
            (X_post_n, np.zeros(len(X_post_n), int)), (X_post_a, np.ones(len(X_post_a), int)))


# ------------------------------------------------------------------ NAB real sensors
NAB_RAW = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/"
NAB_LBL = "https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_windows.json"


def nab_featurize(v, hours, win, hop):
    """Window features: robust stats + activity + autocorr + hour-of-day phase context."""
    feats = []
    for s in range(0, len(v) - win + 1, hop):
        wd = v[s:s + win]
        d1 = np.diff(wd)
        q10, q90 = np.quantile(wd, [0.10, 0.90])
        ac1 = np.corrcoef(wd[:-1], wd[1:])[0, 1] if d1.std() > 1e-12 else 0.0
        h = hours[s + win // 2]
        feats.append([wd.mean(), wd.std(), wd.min(), wd.max(), wd[-1] - wd[0],
                      np.abs(d1).mean(), q90 - q10, ac1,
                      np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)])
    return np.array(feats)


def unix_seconds(t):
    """Timestamps as whole seconds since 1970. pandas 3 no longer stores times in
    nanoseconds, so the unit is set to seconds before the conversion to integers."""
    return pd.to_datetime(t).to_numpy().astype("datetime64[s]").astype(np.int64)


def load_nab(name="machine_temperature_system_failure", win=48, hop=4, train_frac=0.25):
    p = _cache_get(name + ".csv", NAB_RAW + name + ".csv")
    pl = _cache_get("combined_windows.json", NAB_LBL)
    df = pd.read_csv(p)
    v = df.value.values.astype(float)
    ts = unix_seconds(df.timestamp)
    hours = pd.to_datetime(df.timestamp).dt.hour.values + pd.to_datetime(df.timestamp).dt.minute.values / 60
    labels = json.load(open(pl))
    bounds = [(pd.Timestamp(a).value // 10 ** 9, pd.Timestamp(b).value // 10 ** 9)
              for a, b in labels.get(f"realKnownCause/{name}.csv", [])]
    X = nab_featurize(v, hours, win, hop)
    centers = np.arange(0, len(v) - win + 1, hop) + win // 2
    y = np.array([any(a <= ts[c] <= b for a, b in bounds) for c in centers], int)
    n_first = int(np.argmax(y)) if y.any() else len(X)      # first labeled anomaly
    n_train = min(int(train_frac * len(X)), n_first)
    if n_train < 50:
        n_train = min(50, n_first)
    return X[:n_train], X[n_train:], y[n_train:], {"name": name, "d": X.shape[1],
                                                   "n_anom": int(y.sum()),
                                                   "n_train": n_train}


def load_ai4i(n_train=3000, n_test_normal=3000, seed=0):
    p = _cache_get("ai4i2020.csv",
                   "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv")
    df = pd.read_csv(p)
    fails = df[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum(1)
    normal = df[(df["Machine failure"] == 0) & (fails == 0)]
    anom = df[df["Machine failure"] == 1]
    rng = np.random.default_rng(seed)
    F = np.column_stack([
        df["Air temperature [K]"], df["Process temperature [K]"],
        df["Rotational speed [rpm]"], df["Torque [Nm]"], df["Tool wear [min]"],
        df["Process temperature [K]"] - df["Air temperature [K]"],
        df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60])
    Fn = F[normal.index.values]
    Fa = F[anom.index.values]
    tr = rng.choice(len(Fn), n_train, replace=False)
    rest = np.setdiff1d(np.arange(len(Fn)), tr)
    te_n = rng.choice(rest, min(n_test_normal, len(rest)), replace=False)
    X_train = Fn[tr]
    X_test = np.vstack([Fn[te_n], Fa])
    y_test = np.r_[np.zeros(len(te_n), int), np.ones(len(Fa), int)]
    return X_train, X_test, y_test, {"name": "ai4i2020", "d": X_train.shape[1],
                                     "n_anom": int(y_test.sum())}
