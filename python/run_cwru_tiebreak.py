"""Add tie-break rows for the calibrated CWRU baselines (k-means K=32, CBLOF).

The CWRU extrapolation collapse comes from the shared 64-level calibration,
not from the muGLAD scorer. This script shows it: the same top-bucket
tie-break applied to the calibrated k-means and CBLOF twins.
Same folds, seeds and features as run_cwru.py. Appends two method rows to
cwru5.csv (idempotent: removes its own rows first).
"""
import numpy as np
import pandas as pd
import uglad as U
from common import auroc, aupr, kmeans_int8_cal, cblof_int8_cal

COLS = [f"f{i}" for i in range(16)]
dfc = pd.read_csv("../results/cwru_features.csv")
cw = pd.read_csv("../results/cwru5.csv")
cw = cw[~cw.method.isin(["k-means int8 + cal + tie-break", "CBLOF (int8, calib.) + tie-break"])]

def tiebreak(s, u):
    u2 = u.astype(float).copy()
    m = u == u.max()
    if m.sum() > 1:
        order = np.argsort(s[m])
        r = np.empty(m.sum())
        r[order] = np.arange(m.sum()) / m.sum()
        u2[m] = u.max() + r
    return u2

rows = []
for seed in [0, 1, 2, 3, 4]:
    for L in [0, 1, 2, 3]:
        tr = dfc[(dfc.label == 0) & (dfc.load != L)]
        te_n = dfc[(dfc.label == 0) & (dfc.load == L)]
        te_a = dfc[(dfc.label == 1) & (dfc.load == L)]
        Xtr = tr[COLS].values
        Xte = np.vstack([te_n[COLS].values, te_a[COLS].values])
        yte = np.r_[np.zeros(len(te_n), int), np.ones(len(te_a), int)]
        d_km, u_km, _, _ = kmeans_int8_cal(Xtr, Xte, K=32, seed=seed)
        rows.append(dict(seed=seed, load=L, method="k-means int8 + cal + tie-break",
                         auroc=round(auroc(tiebreak(d_km, u_km), yte), 4),
                         aupr=round(aupr(tiebreak(d_km, u_km), yte), 4)))
        d_cb, u_cb, _, _ = cblof_int8_cal(Xtr, Xte, K=32, seed=seed)
        rows.append(dict(seed=seed, load=L, method="CBLOF (int8, calib.) + tie-break",
                         auroc=round(auroc(tiebreak(d_cb, u_cb), yte), 4),
                         aupr=round(aupr(tiebreak(d_cb, u_cb), yte), 4)))
    print("seed", seed, "done")
out = pd.concat([cw, pd.DataFrame(rows)], ignore_index=True)
out.to_csv("../results/cwru5.csv", index=False)
g = out[out.method.str.contains("tie-break")].groupby(["method", "load"]).auroc.agg(["mean", "std"]).round(3)
print(g.to_string())
