"""Seed-0 sensitivity study in int8: branches, weighted Proto-LOF, k_p / k_q and D / K.

Writes results/ablation.csv
"""
import time
import numpy as np
import pandas as pd

import uglad as U
from uglad import _proto_tables
from common import (load_all_cm, load_ecg, auroc, aupr, u_of,
                    kmeans_int8_cal)

CFG_CM = dict(D=32, K=32, nu=0.05)
CFG_ECG = dict(D=64, K=64, nu=0.02, k_p=8)
rows = []


def int8_parts(m, q, Xte):
    Xq = q._q(Xte)
    uG = u_of(q._score_global_int(Xq), q.thG_)
    uL = u_of(q._score_local_int(Xq), q.thL_)
    return {"global": uG, "local": uL,
            "max": np.maximum(uG, uL),
            "mean": np.round(0.5 * (uG + uL)).astype(np.int64)}


def add(experiment, name, method, sc, yte, setting=""):
    rows.append(dict(experiment=experiment, dataset=name, method=method,
                     setting=setting, auroc=round(auroc(sc, yte), 4),
                     aupr=round(aupr(sc, yte), 4) if sc is not None else np.nan))


datasets = load_all_cm()
ecgX = load_ecg(seed=0)
Xtr_e, Xte_e, yte_e = ecgX[0], ecgX[1], ecgX[2]

# ---------- (a) int8 ablation + (b) local variants, all sets
for name in ["synthetic", "ai4i", "nab-machine", "nab-ambient"]:
    t0 = time.time()
    Xtr, Xte, yte = datasets[name]
    m = U.UGLAD(**CFG_CM).fit(Xtr)
    q = U.UGLADQuant(m)
    for meth, sc in int8_parts(m, q, Xte).items():
        add("int8-ablation", name, meth, sc, yte)
    # weighted variant (same everything + counts)
    mw = U.UGLAD(**CFG_CM, weighted=True).fit(Xtr)
    qw = U.UGLADQuant(mw)
    for meth, sc in int8_parts(mw, qw, Xte).items():
        add("int8-ablation", name, meth + " (weighted)", sc, yte)
    add("proto-vs-kmeans", name, "Proto-LOF int8 + cal",
        u_of(q._score_local_int(q._q(Xte)), q.thL_), yte)
    add("proto-vs-kmeans", name, "Proto-LOF-W int8 + cal",
        u_of(qw._score_local_int(qw._q(Xte)), qw.thL_), yte)
    _, u_km, _, _ = kmeans_int8_cal(Xtr, Xte, K=CFG_CM["K"], seed=0)
    add("proto-vs-kmeans", name, "k-means int8 + cal", u_km, yte)
    print(f"(a/b) {name}: {time.time()-t0:.1f}s")

t0 = time.time()
m_e = U.UGLAD(**CFG_ECG).fit(Xtr_e)
q_e = U.UGLADQuant(m_e)
for meth, sc in int8_parts(m_e, q_e, Xte_e).items():
    add("int8-ablation", "ecg", meth, sc, yte_e)
mw_e = U.UGLAD(**CFG_ECG, weighted=True).fit(Xtr_e)
qw_e = U.UGLADQuant(mw_e)
for meth, sc in int8_parts(mw_e, qw_e, Xte_e).items():
    add("int8-ablation", "ecg", meth + " (weighted)", sc, yte_e)
add("proto-vs-kmeans", "ecg", "Proto-LOF int8 + cal",
    u_of(q_e._score_local_int(q_e._q(Xte_e)), q_e.thL_), yte_e)
add("proto-vs-kmeans", "ecg", "Proto-LOF-W int8 + cal",
    u_of(qw_e._score_local_int(qw_e._q(Xte_e)), qw_e.thL_), yte_e)
_, u_km, _, _ = kmeans_int8_cal(Xtr_e, Xte_e, K=CFG_ECG["K"], seed=0)
add("proto-vs-kmeans", "ecg", "k-means int8 + cal", u_km, yte_e)
print(f"(a/b) ecg: {time.time()-t0:.1f}s")


# ---------- (d) k_p / k_q sensitivity, quant rebuilt per combo
def fused_int8_combo(m, Xtr, Xte, kp, kq, nb=64):
    m.k_p_, m.k_q = kp, kq
    m.k_p_ = max(1, min(m.k_p_, len(m.C_) - 1))
    m.order_, m.kd_, m.LRD_ = _proto_tables(
        m.C_, m.k_p_, counts=m.counts_ if m.weighted else None)
    m.calL_ = np.sort(m.score_local(Xtr))
    q2 = U.UGLADQuant(m, n_buckets=nb)
    return q2.score(Xte), q2


for name in ["nab-machine", "ecg"]:
    if name == "ecg":
        Xtr, Xte, yte = Xtr_e, Xte_e, yte_e
    else:
        Xtr, Xte, yte = datasets[name]
    base = dict(CFG_ECG if name == "ecg" else CFG_CM)
    m = U.UGLAD(**base).fit(Xtr)
    for kp in [3, 5, 8, 16]:
        for kq in [3, 5, 8, 16]:
            s, _ = fused_int8_combo(m, Xtr, Xte, kp, kq)
            add("kp-kq", name, f"k_p={kp}, k_q={kq}", s, yte)
    print(f"(d) {name}: grid done")

# ---------- (e) D / K sweep on real data
for name in ["ai4i", "nab-machine", "ecg"]:
    t0 = time.time()
    if name == "ecg":
        Xtr, Xte, yte = Xtr_e, Xte_e, yte_e
    else:
        Xtr, Xte, yte = datasets[name]
    for Dd in [8, 16, 32, 64]:
        for Kk in [8, 16, 32, 64]:
            cfg = dict(CFG_ECG if name == "ecg" else CFG_CM)
            cfg["D"], cfg["K"] = Dd, Kk
            m = U.UGLAD(**cfg).fit(Xtr)
            q = U.UGLADQuant(m)
            add("D-K-sweep", name, f"D={Dd}, K={Kk}", q.score(Xte), yte)
    print(f"(e) {name}: sweep in {time.time()-t0:.1f}s")

df = pd.DataFrame(rows)
df.to_csv("../results/ablation.csv", index=False)
pd.set_option("display.width", 220)
for exp in df.experiment.unique():
    print("=====", exp)
    print(df[df.experiment == exp].drop(columns=["experiment"]).to_string(index=False))
