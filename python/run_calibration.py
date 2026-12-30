"""False-alarm rate with in-sample and cross-fitted calibration, and TPR at 1% / 5% FPR.

Writes results/calibration.csv
"""
import time
import numpy as np
import pandas as pd
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest

import uglad as U
from common import (load_all_cm, load_ecg, auroc, aupr, tpr_at_fpr,
                    quantize_X, cal_buckets, u_of, isqrt_arr,
                    kmeans_int8_cal)

CFG_CM = dict(D=32, K=32, nu=0.05)
CFG_ECG = dict(D=64, K=64, nu=0.02, k_p=8)


def crossfit_buckets(Xtr, cfg, n_buckets=64, n_folds=5):
    """Out-of-fold int8 scores of the muGLAD branches (fold models, full-model
    grid). Returns thresholds thG, thL built from the pooled OOF scores."""
    n = len(Xtr)
    idx = np.arange(n)
    sG_oof, sL_oof = [], []
    for f in range(n_folds):
        te = idx[f::n_folds]
        tr = idx[(f % n_folds)::n_folds] if False else np.setdiff1d(idx, te)
        m = U.UGLAD(**cfg, seed=f).fit(Xtr[tr])
        q = U.UGLADQuant(m)
        Xq = q._q(Xtr[te])
        sG_oof.append(q._score_global_int(Xq))
        sL_oof.append(q._score_local_int(Xq))
    sG = np.concatenate(sG_oof)
    sL = np.concatenate(sL_oof)
    return cal_buckets(sG, n_buckets), cal_buckets(sL, n_buckets)


rows = []
datasets = load_all_cm()
for name in ["synthetic", "ai4i", "nab-machine", "nab-ambient"]:
    t0 = time.time()
    Xtr, Xte, yte = datasets[name]
    cfg = CFG_CM
    # ---- deployed model, in-sample calibration
    m = U.UGLAD(**cfg).fit(Xtr)
    q = U.UGLADQuant(m)
    s_mu = q.score(Xte)
    fpr_in = float((s_mu[yte == 0] >= np.quantile(q.score(Xtr), 0.99)).mean())
    # ---- cross-fitted calibration
    thG_cf, thL_cf = crossfit_buckets(Xtr, cfg)
    q_cf_g = q.thG_.copy()
    Xq = q._q(Xte)
    sG_cf = u_of(q._score_global_int(Xq), thG_cf)
    sL_cf = u_of(q._score_local_int(Xq), thL_cf)
    s_mu_cf = np.maximum(sG_cf, sL_cf)
    thr_cf = np.quantile(np.maximum(u_of(q._score_global_int(q._q(Xtr)), thG_cf),
                                    u_of(q._score_local_int(q._q(Xtr)), thL_cf)), 0.99)
    fpr_cf = float((s_mu_cf[yte == 0] >= thr_cf).mean())
    # ---- matched-FPR TPR for every method
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    sv = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(A)
    s_sv = -sv.decision_function(B)
    lof = LocalOutlierFactor(novelty=True, n_neighbors=20).fit(A)
    s_lof = -lof.decision_function(B)
    iff = IsolationForest(n_estimators=50, random_state=0).fit(A)
    s_if = -iff.score_samples(B)
    d_raw, u_cal, th_km, _ = kmeans_int8_cal(Xtr, Xte, K=cfg["K"], seed=0)
    for meth, sc in [("muGLAD int8", s_mu), ("muGLAD int8 (cross-fitted cal)", s_mu_cf),
                     ("muGLAD float", m.score(Xte)),
                     ("OC-SVM (RBF)", s_sv), ("LOF", s_lof),
                     ("Isolation Forest", s_if), ("k-means int8 + cal", u_cal)]:
        t1, f1 = tpr_at_fpr(sc, yte, 0.01)
        t5, f5 = tpr_at_fpr(sc, yte, 0.05)
        rows.append(dict(dataset=name, method=meth,
                         fpr_deploy=float((np.asarray(sc)[yte == 0] >=
                                           (thr_cf if "cross" in meth else
                                            (np.quantile(m.score(Xtr), 0.99) if meth == "muGLAD float" else 0))).mean())
                         if meth.startswith("muGLAD") else np.nan,
                         tpr_at_fpr1=round(t1, 4), tpr_at_fpr5=round(t5, 4),
                         auroc=round(auroc(sc, yte), 4)))
    rows[-7]["fpr_deploy"] = round(fpr_in, 4)
    rows[-6]["fpr_deploy"] = round(fpr_cf, 4)
    print(f"{name}: done in {time.time()-t0:.1f}s (FPR in-sample {fpr_in:.3f} vs cross-fitted {fpr_cf:.3f})")

# ---- ECG
t0 = time.time()
Xtr, Xte, yte, meta = load_ecg(seed=0)
cfg = CFG_ECG
m = U.UGLAD(**cfg).fit(Xtr)
q = U.UGLADQuant(m)
s_mu = q.score(Xte)
fpr_in = float((s_mu[yte == 0] >= np.quantile(q.score(Xtr), 0.99)).mean())
thG_cf, thL_cf = crossfit_buckets(Xtr, cfg)
Xq = q._q(Xte)
s_mu_cf = np.maximum(u_of(q._score_global_int(Xq), thG_cf),
                     u_of(q._score_local_int(Xq), thL_cf))
thr_cf = np.quantile(np.maximum(u_of(q._score_global_int(q._q(Xtr)), thG_cf),
                                u_of(q._score_local_int(q._q(Xtr)), thL_cf)), 0.99)
fpr_cf = float((s_mu_cf[yte == 0] >= thr_cf).mean())
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
A, B = (Xtr - mu) / sd, (Xte - mu) / sd
sv = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale").fit(A)
s_sv = -sv.decision_function(B)
lof = LocalOutlierFactor(novelty=True, n_neighbors=20).fit(A)
s_lof = -lof.decision_function(B)
iff = IsolationForest(n_estimators=50, random_state=0).fit(A)
s_if = -iff.score_samples(B)
d_raw, u_cal, th_km, _ = kmeans_int8_cal(Xtr, Xte, K=cfg["K"], seed=0)
for meth, sc in [("muGLAD int8", s_mu), ("muGLAD int8 (cross-fitted cal)", s_mu_cf),
                 ("muGLAD float", m.score(Xte)),
                 ("OC-SVM (RBF)", s_sv), ("LOF", s_lof),
                 ("Isolation Forest", s_if), ("k-means int8 + cal", u_cal)]:
    t1, f1 = tpr_at_fpr(sc, yte, 0.01)
    t5, f5 = tpr_at_fpr(sc, yte, 0.05)
    rows.append(dict(dataset="ecg", method=meth,
                     fpr_deploy=np.nan,
                     tpr_at_fpr1=round(t1, 4), tpr_at_fpr5=round(t5, 4),
                     auroc=round(auroc(sc, yte), 4)))
rows[-7]["fpr_deploy"] = round(fpr_in, 4)
rows[-6]["fpr_deploy"] = round(fpr_cf, 4)
print(f"ecg: done in {time.time()-t0:.1f}s (FPR in-sample {fpr_in:.3f} vs cross-fitted {fpr_cf:.3f})")

df = pd.DataFrame(rows)
df.to_csv("../results/calibration.csv", index=False)
pd.set_option("display.width", 200)
print(df.to_string(index=False))
