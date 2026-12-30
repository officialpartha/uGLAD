"""CWRU bearings: leave-one-load-out with 5 seeds, adaptation to a load change,
and the 5-seed ablation on all datasets.

Writes results/cwru5.csv, cwru_adapt.csv and ablation5.csv
"""
import time
import numpy as np
import pandas as pd
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor

import uglad as U
from uglad import _proto_tables
from common import (auroc, aupr, tpr_at_fpr, TinyAE, kmeans_int8_cal,
                    quantize_X, isqrt_arr, cal_buckets, u_of, load_ecg,
                    cblof_int8_cal)

COLS = [f"f{i}" for i in range(16)]
SEEDS = [0, 1, 2, 3, 4]
CFG_CM = dict(D=32, K=32, nu=0.05)
CFG_ECG = dict(D=64, K=64, nu=0.02, k_p=8)


def tiebreak(s, u):
    """Order the ties inside the top calibration bucket by the raw int score."""
    u2 = u.astype(float).copy()
    m = u == u.max()
    if m.sum() > 1:
        order = np.argsort(s[m])
        r = np.empty(m.sum())
        r[order] = np.arange(m.sum()) / m.sum()
        u2[m] = u.max() + r
    return u2


def cwru_fused(m, q, Xte, tb=False):
    Xq = q._q(Xte)
    sG, sL = q._score_global_int(Xq), q._score_local_int(Xq)
    uG = u_of(sG, q.thG_); uL = u_of(sL, q.thL_)
    if tb:
        uG, uL = tiebreak(sG, uG), tiebreak(sL, uL)
    return np.maximum(uG, uL), (sG, sL)


# ---------------------------------------------------------------- CWRU 5 seeds
dfc = pd.read_csv("../results/cwru_features.csv")
rows = []
t0 = time.time()
for seed in SEEDS:
    for L in [0, 1, 2, 3]:
        tr = dfc[(dfc.label == 0) & (dfc.load != L)]
        te_n = dfc[(dfc.label == 0) & (dfc.load == L)]
        te_a = dfc[(dfc.label == 1) & (dfc.load == L)]
        Xtr = tr[COLS].values
        Xte = np.vstack([te_n[COLS].values, te_a[COLS].values])
        yte = np.r_[np.zeros(len(te_n), int), np.ones(len(te_a), int)]
        tag = dict(seed=seed, load=L)
        m = U.UGLAD(**CFG_CM, seed=seed).fit(Xtr)
        q = U.UGLADQuant(m)
        s_fused, _ = cwru_fused(m, q, Xte)
        rows.append(dict(**tag, method="muGLAD int8", auroc=round(auroc(s_fused, yte), 4),
                         aupr=round(aupr(s_fused, yte), 4)))
        s_tb, _ = cwru_fused(m, q, Xte, tb=True)
        rows.append(dict(**tag, method="muGLAD int8 + tie-break", auroc=round(auroc(s_tb, yte), 4),
                         aupr=round(aupr(s_tb, yte), 4)))
        for K, tagm in [(32, "k-means int8 + cal"), (128, "k-means int8 + cal (K=128)")]:
            _, u_km, _, _ = kmeans_int8_cal(Xtr, Xte, K=K, seed=seed)
            rows.append(dict(**tag, method=tagm, auroc=round(auroc(u_km, yte), 4),
                             aupr=round(aupr(u_km, yte), 4)))
        best = None
        for h in [8, 16, 32, 64, 96, 128]:
            ae = TinyAE(h=h, seed=seed, epochs=2000).fit_int8(Xtr)
            if ae.model_bytes() > q.model_bytes():
                break
            best = ae  # largest width that fits the deployed budget
        s_ae_te, s_ae_tr = ae.score_int8(Xte), ae.score_int8(Xtr)
        rows.append(dict(**tag, method="Tiny autoencoder int8 (tuned)",
                         auroc=round(auroc(s_ae_te, yte), 4),
                         aupr=round(aupr(s_ae_te, yte), 4)))
        th_ae = cal_buckets(s_ae_tr, 64)
        rows.append(dict(**tag, method="Tiny autoencoder (tuned, calib.)",
                         auroc=round(auroc(u_of(s_ae_te, th_ae), yte), 4),
                         aupr=round(aupr(u_of(s_ae_te, th_ae), yte), 4)))
        _, u_cb, _, _ = cblof_int8_cal(Xtr, Xte, K=32, seed=seed)
        rows.append(dict(**tag, method="CBLOF (int8, calib.)",
                         auroc=round(auroc(u_cb, yte), 4),
                         aupr=round(aupr(u_cb, yte), 4)))
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        A, B = (Xtr - mu) / sd, (Xte - mu) / sd
        sv = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(A)
        rows.append(dict(**tag, method="OC-SVM (RBF, float)",
                         auroc=round(auroc(-sv.decision_function(B), yte), 4),
                         aupr=round(aupr(-sv.decision_function(B), yte), 4)))
        lof = LocalOutlierFactor(novelty=True, n_neighbors=20).fit(A)
        rows.append(dict(**tag, method="LOF (float)",
                         auroc=round(auroc(-lof.decision_function(B), yte), 4),
                         aupr=round(aupr(-lof.decision_function(B), yte), 4)))
    print(f"cwru seed {seed}: {time.time()-t0:.0f}s")
pd.DataFrame(rows).to_csv("../results/cwru5.csv", index=False)

# ---------------------------------------------------------------- adaptation on the real load change
rows = []
t0 = time.time()
for seed in [0, 1, 2, 3, 4]:
    for L in [0, 3]:
        tr = dfc[(dfc.label == 0) & (dfc.load != L)]
        tr0 = dfc[(dfc.label == 0) & (dfc.load == 0)] if L == 3 else \
              dfc[(dfc.label == 0) & (dfc.load != 1)]
        # train on the OPPOSITE extreme load normals, adapt to load L:
        # L=0: train on load 3 normals; L=3: train on load 0 normals
        train_load = 3 if L == 0 else 0
        tr = dfc[(dfc.label == 0) & (dfc.load == train_load)]
        te_n = dfc[(dfc.label == 0) & (dfc.load == L)]
        te_a = dfc[(dfc.label == 1) & (dfc.load == L)]
        Xtr = tr[COLS].values
        Xte = np.vstack([te_n[COLS].values, te_a[COLS].values])
        yte = np.r_[np.zeros(len(te_n), int), np.ones(len(te_a), int)]
        m = U.UGLAD(**CFG_CM, seed=seed).fit(Xtr)
        q = U.UGLADQuant(m)
        thr0 = np.quantile(q.score(Xtr), 0.99)
        s0 = q.score(Xte)
        rows.append(dict(load=L, seed=seed, method="static (trained on the other extreme)",
                         n_adapt=0, n_eval_normal=int(len(te_n)),
                         fpr=float((s0[yte == 0] >= thr0).mean()),
                         tpr=float((s0[yte == 1] >= thr0).mean()),
                         auroc=round(auroc(s0, yte), 4)))
        # stream adaptation on the FIRST half of the new load's normal windows
        # (time-ordered, boundary window dropped so adapt/eval are disjoint);
        # the second half evaluates the false-alarm rate
        half = len(te_n) // 2
        X_adapt = te_n[COLS].values[:half]
        X_eval_n = te_n[COLS].values[half + 1:]
        Xe = np.vstack([X_eval_n, te_a[COLS].values])
        ye = np.r_[np.zeros(len(X_eval_n), int), np.ones(len(te_a), int)]
        st = U.UGLADStream(m, K_max=48)
        for x in X_adapt:
            st.observe(x)
        m.calL_ = np.sort(m.score_local(X_adapt))
        q2 = U.UGLADQuant(m)
        q2.thG_ = cal_buckets(q2._score_global_int(q2._q(X_adapt)), 64)
        q2.thL_ = cal_buckets(q2._score_local_int(q2._q(X_adapt)), 64)
        thr1 = np.quantile(q2.score(X_adapt), 0.99)
        s1 = q2.score(Xe)
        rows.append(dict(load=L, seed=seed, method="stream-adapted on first half of new-load normals",
                         n_adapt=int(len(X_adapt)), n_eval_normal=int(len(X_eval_n)),
                         fpr=float((s1[ye == 0] >= thr1).mean()),
                         tpr=float((s1[ye == 1] >= thr1).mean()),
                         auroc=round(auroc(s1, ye), 4)))
    print(f"adapt load {L}: {time.time()-t0:.0f}s")
pd.DataFrame(rows).to_csv("../results/cwru_adapt.csv", index=False)

# ---------------------------------------------------------------- ablation over 5 seeds
from common import load_all_cm
datasets = load_all_cm()
ecg = load_ecg(seed=0)
rows = []
t0 = time.time()
def branch_scores(m, q, Xte):
    Xq = q._q(Xte)
    uG = u_of(q._score_global_int(Xq), q.thG_)
    uL = u_of(q._score_local_int(Xq), q.thL_)
    return {"global": uG, "local": uL, "max": np.maximum(uG, uL),
            "mean": np.round(0.5 * (uG + uL)).astype(np.int64)}

for seed in SEEDS:
    for name in ["synthetic", "ai4i", "nab-machine", "nab-ambient"]:
        Xtr, Xte, yte = datasets[name]
        m = U.UGLAD(**CFG_CM, seed=seed).fit(Xtr)
        q = U.UGLADQuant(m)
        for meth, sc in branch_scores(m, q, Xte).items():
            rows.append(dict(dataset=name, seed=seed, method=meth, auroc=round(auroc(sc, yte), 4)))
        mw = U.UGLAD(**CFG_CM, seed=seed, weighted=True).fit(Xtr)
        qw = U.UGLADQuant(mw)
        uLw = u_of(qw._score_local_int(qw._q(Xte)), qw.thL_)
        rows.append(dict(dataset=name, seed=seed, method="local (weighted)", auroc=round(auroc(uLw, yte), 4)))
    Xtr, Xte, yte, meta = load_ecg(seed=seed)
    m = U.UGLAD(**CFG_ECG, seed=seed).fit(Xtr)
    q = U.UGLADQuant(m)
    for meth, sc in branch_scores(m, q, Xte).items():
        rows.append(dict(dataset="ecg", seed=seed, method=meth, auroc=round(auroc(sc, yte), 4)))
    mw = U.UGLAD(**CFG_ECG, seed=seed, weighted=True).fit(Xtr)
    qw = U.UGLADQuant(mw)
    uLw = u_of(qw._score_local_int(qw._q(Xte)), qw.thL_)
    rows.append(dict(dataset="ecg", seed=seed, method="local (weighted)", auroc=round(auroc(uLw, yte), 4)))
    tr = dfc[(dfc.label == 0) & (dfc.load != 0)]
    te_n = dfc[(dfc.label == 0) & (dfc.load == 0)]
    te_a = dfc[(dfc.label == 1) & (dfc.load == 0)]
    Xtr = tr[COLS].values
    Xte = np.vstack([te_n[COLS].values, te_a[COLS].values])
    yte = np.r_[np.zeros(len(te_n), int), np.ones(len(te_a), int)]
    m = U.UGLAD(**CFG_CM, seed=seed).fit(Xtr)
    q = U.UGLADQuant(m)
    s_tb, _ = cwru_fused(m, q, Xte, tb=True)
    for meth, sc in {**branch_scores(m, q, Xte), "max + tie-break": s_tb}.items():
        rows.append(dict(dataset="cwru(load0)", seed=seed, method=meth, auroc=round(auroc(sc, yte), 4)))
    print(f"ablation seed {seed}: {time.time()-t0:.0f}s")
pd.DataFrame(rows).to_csv("../results/ablation5.csv", index=False)

print("done")
