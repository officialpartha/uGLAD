"""Main comparison: 21 methods, 5 seeds, on the four condition-monitoring sets and ECG.

Calibrated baselines use the same (bucket, raw score) tie-break as muGLAD.
The paired tests cover 9 in-class baselines x 5 datasets = 45 tests (Holm).
Writes results/seeds5.csv and results/paired_tests5.csv
"""
import time
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

import uglad as U
from common import (load_all_cm, load_ecg, auroc, aupr, TinyAE, tpr_at_fpr,
                    mahalanobis_int8_cal, pca_int8_cal, tb_composite,
                    kmeans_int8_cal, quantize_X, cal_buckets, u_of, isqrt_arr,
                    cblof_scores, summary_lof_scores, cblof_int8_cal, slof_int8_cal,
                    hbos_scores, hbos_int8_cal, mahalanobis_scores, pca_scores,
                    hst_scores)
import zlib
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans

SEEDS = [0, 1, 2, 3, 4]
CFG_CM = dict(D=32, K=32, nu=0.05)
CFG_ECG = dict(D=64, K=64, nu=0.02, k_p=8)


def _jitter(v, seed, tag):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed * 1000 + zlib.crc32(tag.encode()))
    eps = max(1e-6 * (v.max() - v.min()), 1e-6)
    return v + rng.uniform(0.0, eps, len(v))


def all_rows(name, Xtr, Xte, yte, cfg, seed):
    out = []
    sc_log = {}

    def add(meth, s_te, s_tr, s_te_raw, kb, macs, extra=""):
        """s_te: primary score (calibrated where the method has calibration);
        s_tr: same-family train scores (or None); s_te_raw: raw score (== s_te if none)."""
        s_te = _jitter(s_te, seed, meth)
        s_te_raw = _jitter(s_te_raw, seed, meth + "|raw")
        sc_log[meth] = s_te
        fpr = np.nan
        if s_tr is not None:
            s_tr = np.asarray(s_tr, float)
            thr = np.quantile(s_tr, 0.99)
            fpr = float((s_te[yte == 0] >= thr).mean())
        t1, _ = tpr_at_fpr(s_te, yte, 0.01)
        t5, _ = tpr_at_fpr(s_te, yte, 0.05)
        out.append(dict(dataset=name, seed=seed, method=meth,
                        auroc=round(auroc(s_te, yte), 4),
                        auroc_raw=round(auroc(s_te_raw, yte), 4),
                        aupr=round(aupr(s_te, yte), 4),
                        fpr_deploy=round(fpr, 4) if fpr == fpr else np.nan,
                        tpr_at_fpr1=round(t1, 4), tpr_at_fpr5=round(t5, 4),
                        kb=kb, macs=macs, extra=extra))

    # ---------------- muGLAD ----------------
    m = U.UGLAD(**cfg, seed=seed).fit(Xtr)
    q = U.UGLADQuant(m)
    Xq_te = q._q(Xte)
    raw_te = np.maximum(q._score_global_int(Xq_te), q._score_local_int(Xq_te))
    uG_te, uL_te = q.branch_scores(Xte)
    uG_tr, uL_tr = q.branch_scores(Xtr)
    sG_te = q._score_global_int(q._q(Xte)); sL_te = q._score_local_int(q._q(Xte))
    sG_tr = q._score_global_int(q._q(Xtr)); sL_tr = q._score_local_int(q._q(Xtr))
    tbG_te = tb_composite(uG_te, sG_te, sG_tr); tbL_te = tb_composite(uL_te, sL_te, sL_tr)
    mu_tb_te = np.maximum(tbG_te, tbL_te)
    mu_tb_tr = np.maximum(tb_composite(uG_tr, sG_tr, sG_tr),
                          tb_composite(uL_tr, sL_tr, sL_tr))
    add("muGLAD int8", mu_tb_te, mu_tb_tr, raw_te,
        round(q.model_bytes() / 1024, 2), q.macs())
    add("muGLAD float", m.score(Xte), m.score(Xtr), m.score(Xte),
        round(m.model_bytes() / 1024, 2), m.macs())

    # ---------------- float classics ----------------
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    sv = OneClassSVM(kernel="rbf", nu=cfg["nu"], gamma="scale").fit(A)
    add("OC-SVM (RBF)", -sv.decision_function(B), -sv.decision_function(A),
        -sv.decision_function(B),
        round(len(sv.support_) * (A.shape[1] + 1) * 4 / 1024, 2), len(sv.support_) * A.shape[1])
    lof = LocalOutlierFactor(novelty=True, n_neighbors=20).fit(A)
    add("LOF", -lof.decision_function(B), -lof.decision_function(A),
        -lof.decision_function(B),
        round(len(A) * A.shape[1] * 4 / 1024, 2), len(A) * A.shape[1])
    iff = IsolationForest(n_estimators=50, random_state=seed).fit(A)
    add("Isolation Forest", -iff.score_samples(B), -iff.score_samples(A),
        -iff.score_samples(B),
        round(sum(e.tree_.node_count for e in iff.estimators_) * 16 / 1024, 2), 400)

    # ---------------- k-means, both budgets ----------------
    Xq_tr, Xq_te2 = quantize_X(Xtr, Xte)
    for K, tag in [(cfg["K"], "k-means int8 + cal"), (4 * cfg["K"], "k-means int8 + cal (K=128)")]:
        d_te, u_te, u_tr, info = kmeans_int8_cal(Xtr, Xte, K=K, seed=seed)
        d_tr_raw, u_tr_raw, _, _ = kmeans_int8_cal(Xtr, Xtr, K=K, seed=seed)
        add(tag, tb_composite(u_te, d_te, d_tr_raw), tb_composite(u_tr_raw, d_tr_raw, d_tr_raw), d_te,
            info["kb"] if K == cfg["K"] else round((K * Xq_tr.shape[1] + 4 * K + 256) / 1024, 2),
            info["macs"] if K == cfg["K"] else K * Xq_tr.shape[1])

    # ---------------- autoencoders ----------------
    ae = TinyAE(h=8, seed=seed).fit_int8(Xtr)
    add("Tiny autoencoder int8", ae.score_int8(Xte), ae.score_int8(Xtr), ae.score_int8(Xte),
        round(ae.model_bytes() / 1024, 2), ae.macs())
    budget = q.model_bytes()
    best = None
    for h in [8, 16, 32, 64, 96, 128]:
        ae_c = TinyAE(h=h, seed=seed, epochs=2000).fit_int8(Xtr)
        if ae_c.model_bytes() > budget:
            break
        best = (h, ae_c)
    h_t, ae_t = best
    s_te_t, s_tr_t = ae_t.score_int8(Xte), ae_t.score_int8(Xtr)
    add("Tiny autoencoder int8 (tuned)", s_te_t, s_tr_t, s_te_t,
        round(ae_t.model_bytes() / 1024, 2), ae_t.macs(), f"h={h_t} equal-budget")
    th_ae = cal_buckets(s_tr_t, 64)
    add("Tiny autoencoder (tuned, calib.)",
        tb_composite(u_of(s_te_t, th_ae), s_te_t, s_tr_t),
        tb_composite(u_of(s_tr_t, th_ae), s_tr_t, s_tr_t), s_te_t,
        round(ae_t.model_bytes() / 1024, 2), ae_t.macs())

    # ---------------- CBLOF / summary LOF ----------------
    s_cb, info = cblof_scores(Xtr, Xte, K=cfg["K"], seed=seed)
    add("CBLOF", s_cb, None, s_cb, info["kb"], info["macs"])
    s_te_c, u_te_c, u_tr_c, info_c = cblof_int8_cal(Xtr, Xte, K=cfg["K"], seed=seed)
    s_tr_c, _, _, _ = cblof_int8_cal(Xtr, Xtr, K=cfg["K"], seed=seed)
    add("CBLOF (int8, calib.)", tb_composite(u_te_c, s_te_c, s_tr_c),
        tb_composite(u_tr_c, s_tr_c, s_tr_c), s_te_c, info_c["kb"], info_c["macs"])
    s_sl, info = summary_lof_scores(Xtr, Xte, K=cfg["K"], m=32 if cfg["K"] == 32 else 64, seed=seed)
    add("Summary LOF (MiLOF-style)", s_sl, None, s_sl, info["kb"], info["macs"])
    mm = 32 if cfg["K"] == 32 else 64
    s_te_l, u_te_l, u_tr_l, s_tr_l, info_l = slof_int8_cal(Xtr, Xte, K=cfg["K"], m=mm, seed=seed)
    add("Summary LOF (int8, calib.)", tb_composite(u_te_l, s_te_l, s_tr_l),
        tb_composite(u_tr_l, s_tr_l, s_tr_l), s_te_l, info_l["kb"], info_l["macs"])

    # ---------------- NEW baselines ----------------
    s_te_h, s_tr_h, info = hbos_scores(A, B, seed=seed)
    add("HBOS", s_te_h, s_tr_h, s_te_h, info["kb"], info["macs"])
    r_h, u_h_te, u_h_tr, info_h = hbos_int8_cal(Xtr, Xte, seed=seed)
    r_h_tr, _, _, _ = hbos_int8_cal(Xtr, Xtr, seed=seed)
    add("HBOS (int8, calib.)", tb_composite(u_h_te, r_h, r_h_tr),
        tb_composite(u_h_tr, r_h_tr, r_h_tr), r_h, info_h["kb"], info_h["macs"])
    s_te_m, s_tr_m, info = mahalanobis_scores(A, B, seed=seed)
    add("Mahalanobis", s_te_m, s_tr_m, s_te_m, info["kb"], info["macs"])
    s_te_p, s_tr_p, info = pca_scores(A, B, seed=seed)
    add("PCA reconstruction", s_te_p, s_tr_p, s_te_p, info["kb"], info["macs"])
    r_m8, u_m8_te, u_m8_tr, s_m8_tr, info_m8 = mahalanobis_int8_cal(Xtr, Xte, seed=seed)
    add("Mahalanobis (int8, calib.)", tb_composite(u_m8_te, r_m8, s_m8_tr),
        tb_composite(u_m8_tr, s_m8_tr, s_m8_tr), r_m8, info_m8["kb"], info_m8["macs"])
    r_p8, u_p8_te, u_p8_tr, s_p8_tr, info_p8 = pca_int8_cal(Xtr, Xte, seed=seed)
    add("PCA (int8, calib.)", tb_composite(u_p8_te, r_p8, s_p8_tr),
        tb_composite(u_p8_tr, s_p8_tr, s_p8_tr), r_p8, info_p8["kb"], info_p8["macs"])
    s_te_h2, s_tr_h2, info = hst_scores(A, B, seed=seed)
    add("Half-Space Trees", s_te_h2, s_tr_h2, s_te_h2, info["kb"], info["macs"])
    return out, sc_log


rows = []
datasets = load_all_cm()
for name in ["synthetic", "ai4i", "nab-machine", "nab-ambient"]:
    t0 = time.time()
    Xtr, Xte, yte = datasets[name]
    for seed in SEEDS:
        sub, _ = all_rows(name, Xtr, Xte, yte, CFG_CM, seed)
        rows += sub
    print(f"{name}: done in {time.time()-t0:.0f}s", flush=True)

t0 = time.time()
for seed in SEEDS:
    Xtr, Xte, yte, meta = load_ecg(seed=seed)
    syms = np.array(meta["test_symbols"])
    veb = np.isin(syms, list("VEF"))
    sveb = np.isin(syms, list("AaSJ"))
    sub, sc_log = all_rows("ecg", Xtr, Xte, yte, CFG_ECG, seed)
    for r in sub:
        sc = sc_log[r["method"]]
        yy = yte[veb | (~veb & (yte == 0))]
        ss = sc[veb | (~veb & (yte == 0))]
        r["veb_auroc"] = round(auroc(ss, yy), 4)
        yy = yte[sveb | (~sveb & (yte == 0))]
        ss = sc[sveb | (~sveb & (yte == 0))]
        r["sveb_auroc"] = round(auroc(ss, yy), 4)
    rows += sub
    print(f"ecg seed {seed}: {time.time()-t0:.0f}s cumulative", flush=True)

df = pd.DataFrame(rows)
df.to_csv("../results/seeds5.csv", index=False)
print("saved seeds5.csv", df.shape, flush=True)

# ---------------------------------------------------------------- paired tests (9 in-class, 45 tests)
BASELINES = ["k-means int8 + cal", "k-means int8 + cal (K=128)",
             "Tiny autoencoder int8 (tuned)", "Tiny autoencoder (tuned, calib.)",
             "CBLOF (int8, calib.)", "Summary LOF (int8, calib.)", "HBOS (int8, calib.)",
             "Mahalanobis (int8, calib.)", "PCA (int8, calib.)"]
rows = []
for dsn in df.dataset.unique():
    base = df[(df.dataset == dsn) & (df.method == "muGLAD int8")].set_index("seed").auroc
    for meth in BASELINES:
        other = df[(df.dataset == dsn) & (df.method == meth)].set_index("seed").auroc
        common = sorted(set(base.index) & set(other.index))
        t, p = ttest_rel(base.loc[common], other.loc[common])
        rows.append(dict(dataset=dsn, muGLAD_vs=meth,
                         diff=round(float((base.loc[common] - other.loc[common]).mean()), 4),
                         t=round(float(t), 3), p=round(float(p), 5)))
pt = pd.DataFrame(rows).dropna(subset=["p"]).sort_values("p").reset_index(drop=True)
n = len(pt)
adj, runmax = [], 0.0
for i, p in enumerate(pt.p.values):
    runmax = max(runmax, min(1.0, (n - i) * p))
    adj.append(round(runmax, 5))
pt["p_holm"] = adj
pt = pt.sort_values(["dataset", "muGLAD_vs"])
pt.to_csv("../results/paired_tests5.csv", index=False)
print("saved paired_tests5.csv", pt.shape, flush=True)
