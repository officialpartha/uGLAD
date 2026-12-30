"""Shared helpers: dataset loading, metrics, int8 helpers and the baselines."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import average_precision_score

import uglad as U
import data as D
import medical_data as MD

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RES, exist_ok=True)

CM_ORDER = ["synthetic", "ai4i", "nab-machine", "nab-ambient"]


# ----------------------------------------------------------------- datasets
def load_all_cm():
    """The four condition-monitoring sets, seed 0."""
    out = {}
    r = D.synth_vibration()
    out["synthetic"] = (r[0], r[1], r[2])
    r = D.load_ai4i()
    out["ai4i"] = (r[0], r[1], r[2])
    for nm, key in [("machine_temperature_system_failure", "nab-machine"),
                    ("ambient_temperature_system_failure", "nab-ambient")]:
        A, B, ytr, meta = D.load_nab(nm)
        out[key] = (A, B, ytr)
    return out


def load_ecg(seed=0):
    Xtr, Xte, yte, meta = MD.mitdb_split(seed=seed)
    return Xtr, Xte, yte, meta


# ----------------------------------------------------------------- metrics
def auroc(scores, y):
    return U.auroc(scores, y)


def aupr(scores, y):
    return float(average_precision_score(np.asarray(y), np.asarray(scores, float)))


def tpr_at_fpr(scores, y, fpr_target):
    """Threshold on the TEST normal quantile (diagnostic matched-FPR protocol).
    Returns (tpr, achieved_fpr)."""
    scores, y = np.asarray(scores, float), np.asarray(y).astype(int)
    neg = scores[y == 0]
    thr = np.quantile(neg, 1.0 - fpr_target)
    return float((scores[y == 1] >= thr).mean()), float((neg >= thr).mean())


# ----------------------------------------------------------------- int8 helpers
def quantize_X(Xtr, Xte):
    """Per-feature int8 grid, exactly like the deployed path."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    sx = np.maximum(np.abs((Xtr - mu) / sd).max(0), 1e-6) / 127.0
    def q(X):
        Xs = (X - mu) / sd
        return np.clip(np.round(Xs / sx), -127, 127).astype(np.int64)
    return q(Xtr), q(Xte)


def isqrt_arr(d2):
    return np.floor(np.sqrt(np.maximum(d2, 0))).astype(np.int64)


def cal_buckets(train_scores, nb=64):
    """64 rank buckets from sorted training scores."""
    s = np.sort(np.asarray(train_scores, float))
    return np.round(np.quantile(s, np.linspace(0, 1, nb + 1)[1:-1]))


def u_of(scores, th):
    return np.searchsorted(np.asarray(th), scores, side="right")


# ----------------------------------------------------------------- baselines
class TinyAE:
    """d -> h -> d autoencoder, ReLU bottleneck.

    Float training: Adam on MSE, seeded. Deployed path: int8 weights AND
    int8 activations with fixed scales measured on the training set; the
    score keeps the quantization rounding, which is the point of the test.
    """

    def __init__(self, h=8, seed=0, epochs=600, lr=3e-3):
        self.h, self.seed, self.epochs, self.lr = h, seed, epochs, lr

    def fit(self, Xtr):
        rng = np.random.default_rng(self.seed)
        self.mu_, self.sd_ = Xtr.mean(0), Xtr.std(0) + 1e-9
        X = (Xtr - self.mu_) / self.sd_
        d = X.shape[1]
        W1 = rng.normal(0, np.sqrt(2 / d), (d, self.h))
        b1 = np.zeros(self.h)
        W2 = rng.normal(0, np.sqrt(2 / self.h), (self.h, d))
        b2 = np.zeros(d)
        P = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
        m = {k: np.zeros_like(v) for k, v in P.items()}
        v = {k: np.zeros_like(v) for k, v in P.items()}
        for t in range(1, self.epochs + 1):
            z1 = X @ W1 + b1
            a1 = np.maximum(z1, 0)
            z2 = a1 @ W2 + b2
            e = 2 * (z2 - X) / len(X)
            grads = {"W2": a1.T @ e, "b2": e.sum(0),
                     "W1": X.T @ ((e @ W2.T) * (z1 > 0)),
                     "b1": ((e @ W2.T) * (z1 > 0)).sum(0)}
            for k, g in grads.items():
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                P[k] -= self.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            W1, b1, W2, b2 = P["W1"], P["b1"], P["W2"], P["b2"]
        self.W1_, self.b1_, self.W2_, self.b2_ = W1, b1, W2, b2
        return self

    def _std(self, X):
        return (X - self.mu_) / self.sd_

    def score(self, X):
        Xs = self._std(X)
        A = np.maximum(Xs @ self.W1_ + self.b1_, 0)
        R = A @ self.W2_ + self.b2_
        return ((R - Xs) ** 2).mean(1)

    # ---- int8 deployment (same grid as the rest of the kit)
    def fit_int8(self, Xtr):
        self.fit(Xtr)
        mu, sd = self.mu_, self.sd_
        sx = np.maximum(np.abs(self._std(Xtr)).max(0), 1e-6) / 127.0
        self.sx_ = sx
        Xs = self._std(Xtr)
        A = np.maximum(Xs @ self.W1_ + self.b1_, 0)
        self.a1_ = max(np.abs(A).max(), 1e-6) / 127.0
        # layer 1, input grid folded into the weights
        W1f = self.W1_ * sx[:, None]
        self.sW1_ = np.abs(W1f).max() / 127.0
        self.W1q = np.clip(np.round(W1f / self.sW1_), -127, 127).astype(np.int64)
        self.b1q = self.b1_
        # layer 2, activation scale folded into the weights
        W2f = self.W2_ * self.a1_
        self.sW2_ = np.abs(W2f).max() / 127.0
        self.W2q = np.clip(np.round(W2f / self.sW2_), -127, 127).astype(np.int64)
        self.b2q = self.b2_
        return self

    def score_int8(self, X):
        Xq = np.clip(np.round(self._std(X) / self.sx_), -127, 127)
        h = Xq @ self.W1q                        # int accumulators
        h = np.clip(np.round(h * (self.sW1_ / self.a1_) + self.b1q / self.a1_),
                    -127, 127)                   # int8 activations
        R = h @ self.W2q * (self.sW2_ / 1.0) + self.b2q   # recon, standardized units
        Xs = Xq * self.sx_
        return ((R - Xs) ** 2).mean(1)

    def model_bytes(self):
        d = self.W1q.shape[0]
        return 2 * d * self.h + self.h + d + self.h + d + 4 * len(self.sx_) + 8

    def macs(self):
        d = self.W1q.shape[0]
        return 2 * d * self.h


def cblof_scores(Xtr, Xte, K=32, beta=5.0, seed=0):
    """Cluster-based local outlier factor (He et al. 2003), float, int8-able."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    km = KMeans(K, n_init=4, random_state=seed).fit(A)
    sizes = np.bincount(km.labels_, minlength=K)
    big = sizes >= beta * sizes.mean()
    if big.sum() == 0:
        big = sizes == sizes.max()
    CB = km.cluster_centers_[big]
    def score(X):
        d_all = np.sqrt(((X[:, None, :] - km.cluster_centers_[None]) ** 2).sum(2))
        nearest = d_all.argmin(1)
        in_big = big[nearest]
        d_big = np.sqrt(((X[:, None, :] - CB[None]) ** 2).sum(2)).min(1)
        own = d_all[np.arange(len(X)), nearest]
        return np.where(in_big, d_big, own)
    n_big = int(big.sum())
    return score(B), dict(kb=round(K * A.shape[1] / 1024, 2),
                          macs=int(K * A.shape[1]), note=f"{n_big} large clusters")


def summary_lof_scores(Xtr, Xte, K=32, m=32, k=20, seed=0):
    """MiLOF-style summary LOF: K centroids + m stored points, LOF on the summary."""
    from sklearn.neighbors import LocalOutlierFactor as LOF
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    km = KMeans(K, n_init=4, random_state=seed).fit(A)
    rng = np.random.default_rng(seed)
    sample = A[rng.choice(len(A), min(m, len(A)), replace=False)]
    S = np.vstack([km.cluster_centers_, sample])
    lof = LOF(n_neighbors=min(k, len(S) - 1), novelty=True).fit(S)
    size_kb = round((S.size * 4 + 2 * len(S) * 4) / 1024, 2)
    return -lof.decision_function(B), dict(kb=size_kb, macs=int(len(S) * A.shape[1] + len(S)),
                                           note="summary LOF (centroids+points)")


def kmeans_int8_cal(Xtr, Xte, K=32, nb=64, seed=0):
    """k-means distance on the int8 grid with the same 64-bucket rank calibration
    as muGLAD.
    Returns (raw_test_scores, calibrated_u, thresholds, info)."""
    Xq_tr, Xq_te = quantize_X(Xtr, Xte)
    km = KMeans(K, n_init=4, random_state=seed).fit(Xq_tr)
    Cq = np.clip(np.round(km.cluster_centers_), -127, 127).astype(np.int64)
    def d_int(Xq):
        return isqrt_arr(((Xq[:, None, :] - Cq[None]) ** 2).sum(2)).min(1)
    d_tr = d_int(Xq_tr)
    th = cal_buckets(d_tr, nb)
    d_te = d_int(Xq_te)
    info = dict(kb=round((K * Xq_tr.shape[1] + 4 * K + 4 * nb) / 1024, 2),
                macs=int(K * Xq_tr.shape[1]))
    return d_te, u_of(d_te, th), th, info


def uglad_global_int8(quant, Xte):
    """Deployed global branch alone (RFF OC-SVM int8), calibrated."""
    Xq = quant._q(Xte)
    sG = quant._score_global_int(Xq)
    return u_of(sG, quant.thG_)


def cblof_int8_cal(Xtr, Xte, K=32, beta=5.0, nb=64, seed=0):
    """CBLOF on the int8 grid with the same 64-bucket rank calibration as muGLAD.
    Returns (raw_te, u_te, u_tr, info)."""
    Xq_tr, Xq_te = quantize_X(Xtr, Xte)
    km = KMeans(K, n_init=4, random_state=seed).fit(Xq_tr)
    Cq = np.clip(np.round(km.cluster_centers_), -127, 127).astype(np.int64)
    sizes = np.bincount(km.labels_, minlength=K)
    big = sizes >= beta * sizes.mean()
    if big.sum() == 0:
        big = sizes == sizes.max()
    CB = Cq[big]

    def sc(Xq):
        d_all = isqrt_arr(((Xq[:, None, :] - Cq[None]) ** 2).sum(2))
        nearest = d_all.argmin(1)
        d_big = isqrt_arr(((Xq[:, None, :] - CB[None]) ** 2).sum(2)).min(1)
        own = d_all[np.arange(len(Xq)), nearest]
        return np.where(big[nearest], d_big, own)

    s_tr, s_te = sc(Xq_tr), sc(Xq_te)
    th = cal_buckets(s_tr, nb)
    kb = round((K * Xq_tr.shape[1] + 2 * K + 4 * nb) / 1024, 2)
    return s_te, u_of(s_te, th), u_of(s_tr, th), dict(kb=kb, macs=int(2 * K * Xq_tr.shape[1]))


def slof_int8_cal(Xtr, Xte, K=32, m=32, k=20, nb=64, seed=0):
    """MiLOF-style summary LOF with int8 stored tables (centroids + points) and the
    shared 64-bucket calibration. lrd ratios evaluated in float. Returns (raw_te, u_te, u_tr, info)."""
    Xq_tr, Xq_te = quantize_X(Xtr, Xte)
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(Xq_tr))
    n_fit = int(0.6 * len(perm))
    fit_idx, cal_idx = perm[:n_fit], perm[n_fit:]
    km = KMeans(K, n_init=4, random_state=seed).fit(Xq_tr[fit_idx])
    Cq = np.clip(np.round(km.cluster_centers_), -127, 127)
    sample = Xq_tr[fit_idx][rng.choice(n_fit, min(m, n_fit), replace=False)]
    S = np.vstack([Cq, sample]).astype(float)
    lof = LocalOutlierFactor(n_neighbors=min(k, len(S) - 1), novelty=True).fit(S)
    # calibrate on the held-out half: scores of S on itself sit near 1.0
    # and would set the alarm threshold too low
    s_tr = -lof.score_samples(Xq_tr[cal_idx].astype(float))
    s_te = -lof.score_samples(Xq_te.astype(float))
    th = cal_buckets(s_tr, nb)
    kb = round((S.size + 4 * len(S) + 4 * nb) / 1024, 2)
    return s_te, u_of(s_te, th), u_of(s_tr, th), s_tr, dict(kb=kb, macs=int(len(S) * Xq_tr.shape[1] + len(S)))


def hbos_scores(Xtr, Xte, bins=16, seed=0):
    """Histogram-based outlier score (Goldstein & Deng 2012), float. Lower density = more anomalous."""
    eps = 1e-12
    edges, logp = [], []
    for j in range(Xtr.shape[1]):
        lo_j, hi_j = Xtr[:, j].min(), Xtr[:, j].max()
        width = (hi_j - lo_j) / bins + 1e-12
        e = lo_j + width * np.arange(bins + 1)
        e[0], e[-1] = -np.inf, np.inf
        h, _ = np.histogram(Xtr[:, j], bins=e)
        p = (h + 1e-3) / (len(Xtr) * bins)
        edges.append(e)
        logp.append(np.log(p + eps))
    def sc(X):
        tot = np.zeros(len(X))
        for j in range(X.shape[1]):
            idx = np.clip(np.searchsorted(edges[j][1:-1], X[:, j]), 0, bins - 1)
            tot += logp[j][idx]
        return -tot
    kb = round((bins * Xtr.shape[1] * 8) / 1024, 2)
    return sc(Xte), sc(Xtr), dict(kb=kb, macs=int(Xtr.shape[1] * 3))


def hbos_int8_cal(Xtr, Xte, bins=16, nb=64, seed=0):
    """HBOS on int8 features with log-density tables scaled to int16 and the shared
    64-bucket calibration. Returns (raw_te, u_te, u_tr, info)."""
    Xq_tr, Xq_te = quantize_X(Xtr, Xte)
    eps = 1e-12
    edges, tab = [], []
    for j in range(Xq_tr.shape[1]):
        lo_j, hi_j = Xq_tr[:, j].min(), Xq_tr[:, j].max()
        step = max(1, int(np.ceil((hi_j - lo_j) / bins)))
        e = (lo_j + step * np.arange(bins + 1)).astype(np.int64)
        e[0], e[-1] = -(1 << 30), (1 << 30)
        h, _ = np.histogram(Xq_tr[:, j], bins=e)
        p = (h + 1e-3) / (len(Xq_tr) * bins)
        tab.append(np.round(-np.log(p + eps) * 256).astype(np.int32))
        edges.append(e)
    def sc(Xq):
        tot = np.zeros(len(Xq), dtype=np.int64)
        for j in range(Xq.shape[1]):
            idx = np.clip(np.searchsorted(edges[j][1:-1], Xq[:, j]), 0, bins - 1)
            tot += tab[j][idx]
        return tot.astype(float)
    s_tr, s_te = sc(Xq_tr), sc(Xq_te)
    th = cal_buckets(s_tr, nb)
    kb = round((bins * Xq_tr.shape[1] * (4 + 4)) / 1024, 2)
    return s_te, u_of(s_te, th), u_of(s_tr, th), dict(kb=kb, macs=int(Xq_tr.shape[1] * 3))


def mahalanobis_scores(Xtr, Xte, seed=0):
    """Squared Mahalanobis distance to the normal mean, float."""
    mu = Xtr.mean(0)
    C = np.cov(Xtr, rowvar=False) + 1e-6 * np.eye(Xtr.shape[1])
    Ci = np.linalg.inv(C)
    def sc(X):
        d = X - mu
        return np.einsum("ij,jk,ik->i", d, Ci, d)
    kb = round((Xtr.shape[1] ** 2 + Xtr.shape[1]) * 4 / 1024, 2)
    return sc(Xte), sc(Xtr), dict(kb=kb, macs=int(Xtr.shape[1] ** 2))


def pca_scores(Xtr, Xte, n_comp=None, seed=0):
    """PCA reconstruction error, float."""
    d = Xtr.shape[1]
    if n_comp is None:
        n_comp = max(1, d - 2)
    mu = Xtr.mean(0)
    Xc = Xtr - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:n_comp].T
    def sc(X):
        r = X - mu - (X - mu) @ V @ V.T
        return (r ** 2).sum(1)
    kb = round((V.size + d) * 4 / 1024, 2)
    return sc(Xte), sc(Xtr), dict(kb=kb, macs=int(V.size))


def hst_scores(Xtr, Xte, n_trees=25, depth=8, seed=0):
    """Half-Space Trees (Tan et al. 2011), mass-based score on [0,1]^d, float.
    Lower leaf mass = more anomalous. Vectorised level-order traversal."""
    rng = np.random.default_rng(seed)
    d = Xtr.shape[1]
    lo, hi = Xtr.min(0) - 1e-9, Xtr.max(0) + 1e-9
    Xtr_n = (Xtr - lo) / (hi - lo + 1e-12)
    Xte_n = (Xte - lo) / (hi - lo + 1e-12)
    n_nodes = 2 ** (depth + 1) - 1
    n_leaf = 2 ** depth
    F = rng.integers(0, d, size=(n_trees, n_nodes))
    S = rng.uniform(0.25, 0.75, size=(n_trees, n_nodes))
    tr = np.arange(n_trees)[:, None]

    def leaf_index(Xn):
        node = np.zeros((n_trees, len(Xn)), dtype=np.int32)
        for _ in range(depth):
            f = F[tr, node]
            sp = S[tr, node]
            go_l = np.take_along_axis(Xn[None, :, :], f[:, :, None], axis=2)[:, :, 0] < sp
            node = node * 2 + 1 + (~go_l)
        return node

    li_tr, li_te = leaf_index(Xtr_n), leaf_index(Xte_n)
    p_all = np.empty((n_trees, n_nodes))
    for t in range(n_trees):
        m = np.bincount(li_tr[t], minlength=n_nodes).astype(float)
        p_all[t] = (m + 1.0) / (n_leaf + m.sum())
    out_te = -np.log(np.take_along_axis(p_all, li_te, axis=1) + 1e-12).sum(0)
    out_tr = -np.log(np.take_along_axis(p_all, li_tr, axis=1) + 1e-12).sum(0)
    return out_te, out_tr, dict(kb=round(n_trees * n_nodes * (1 + 4) / 1024, 2),
                                macs=int(n_trees * depth * 2))


# ----------------------------------------------------------------- calibrated baselines
def tb_composite(u, raw, raw_ref):
    """Deployed tie-broken score for any calibrated baseline: the 64-level
    bucket as the coarse part, the raw score rescaled with the TRAINING raw
    range as the fine part (monotone lexicographic in (u, raw)). Same
    semantics as the muGLAD top-bucket tie-break, in pipeline float form."""
    u = np.asarray(u, float)
    raw = np.asarray(raw, float)
    lo, hi = float(np.min(raw_ref)), float(np.max(raw_ref))
    frac = np.clip((raw - lo) / (hi - lo + 1e-9), 0.0, 1.0)
    return u + frac


def mahalanobis_int8_cal(Xtr, Xte, nb=64, seed=0):
    """Mahalanobis distance with int8 stored tables: mean int8 (per-feature
    scale), precision-matrix rows int8 with per-row scale, int64 quadratic
    form. Same 64-bucket calibration as muGLAD."""
    Xq_tr, Xq_te = quantize_X(Xtr, Xte)
    d = Xq_tr.shape[1]
    mu_q = np.round(Xq_tr.mean(0))
    D_tr = Xq_tr - mu_q
    C = (D_tr.T @ D_tr) / len(D_tr) + 1e-6 * np.eye(d)
    Ci = np.linalg.inv(C)
    scale = np.abs(Ci).max(1) / 127.0 + 1e-12
    Pq = np.clip(np.round(Ci / scale[:, None]), -127, 127)

    def sc(Xq):
        D = Xq - mu_q
        out = np.zeros(len(Xq), dtype=np.int64)
        for i in range(d):
            lin = (D @ Pq[i].astype(np.int64)) * scale[i]
            out += (lin * D[:, i]).astype(np.int64)
        return out.astype(float)

    s_tr, s_te = sc(Xq_tr), sc(Xq_te)
    th = cal_buckets(s_tr, nb)
    kb = round((d * d + d + d + 4 * nb) / 1024, 2)
    return s_te, u_of(s_te, th), u_of(s_tr, th), s_tr, dict(kb=kb, macs=int(d * d))


def pca_int8_cal(Xtr, Xte, nb=64, seed=0, n_comp=None):
    """PCA reconstruction error with int8 stored tables: mean int8, component
    rows int8 with per-row scale, int64 reconstruction. Same calibration."""
    Xq_tr, Xq_te = quantize_X(Xtr, Xte)
    d = Xq_tr.shape[1]
    if n_comp is None:
        n_comp = max(1, d - 2)
    mu_q = np.round(Xq_tr.mean(0))
    Xc = Xq_tr - mu_q
    C = (Xc.T @ Xc) / len(Xc) + 1e-9 * np.eye(d)
    w, V = np.linalg.eigh(C)
    V = V[:, ::-1][:, :n_comp].T          # rows = components
    scale = np.abs(V).max(1) / 127.0 + 1e-12
    Vq = np.clip(np.round(V / scale[:, None]), -127, 127)

    def sc(Xq):
        D = Xq - mu_q
        tot = (D.astype(np.int64) ** 2).sum(1).astype(np.float64)
        for r in range(n_comp):
            p = (D @ Vq[r].astype(np.int64)) * scale[r]
            tot -= p ** 2
        return np.maximum(tot, 0.0)

    s_tr, s_te = sc(Xq_tr), sc(Xq_te)
    th = cal_buckets(s_tr, nb)
    kb = round((n_comp * d + n_comp + n_comp + d + 4 * nb) / 1024, 2)
    return s_te, u_of(s_te, th), u_of(s_tr, th), s_tr, dict(kb=kb, macs=int(n_comp * d + d))
