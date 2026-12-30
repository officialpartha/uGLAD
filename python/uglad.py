"""
muGLAD - micro Global-Local Anomaly Detector (reference implementation)
=======================================================================
Branch A (global):  Random-Fourier-Feature linear One-Class SVM, int8 inference path
Branch B (local):   Proto-LOF: LOF semantics on K prototypes with precomputed LRD
Fusion:             p-value calibration + Tippett max-combination
"""
import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.cluster import KMeans
from sklearn.svm import OneClassSVM

COS_LUT = np.round(32767 * np.cos(2 * np.pi * np.arange(256) / 256)).astype(np.int64)


# ----------------------------------------------------------------------------- features
def window_features(win, fs, n_bands=10, fmax=None):
    """Statistical + spectral-band features for one window (1-D np array)."""
    win = np.asarray(win, float)
    t = []
    rms = np.sqrt(np.mean(win ** 2)) + 1e-12
    t += [rms, win.std(), win.max() - win.min(),
          (win.max() - win.min()) / rms,                 # crest
          kurtosis(win, fisher=False), skew(win)]
    n = len(win)
    fmax = fmax or fs / 2
    spec = np.abs(np.fft.rfft(win - win.mean())) ** 2
    freqs = np.fft.rfftfreq(n, 1 / fs)
    edges = np.linspace(0, fmax, n_bands + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (freqs >= lo) & (freqs < hi)
        t.append(np.log10(spec[m].sum() + 1e-9))
    return np.array(t)


# ----------------------------------------------------------------------------- float model
def _median_gamma(X, seed=0, m=200):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(m, len(X)), replace=False)
    D2 = np.sum((X[idx][:, None] - X[idx][None]) ** 2, axis=2)
    med = max(np.median(D2[np.triu_indices(len(idx), 1)]), 1e-6)
    return 1.0 / (2.0 * med)                          # k(x,x')=exp(-g||x-x'||^2)


def _proto_tables(C, k_p, eps=1e-9, counts=None):
    """Precompute k-distances, reachability and LRD for the prototype set (float).
    With counts, the mean reachability is weighted by cluster sizes (weighted variant)."""
    Dp = np.sqrt(np.sum((C[:, None] - C[None]) ** 2, 2) + eps)
    np.fill_diagonal(Dp, np.inf)
    order = np.argsort(Dp, axis=1)[:, :k_p]           # neighbour indices
    kd = Dp[np.arange(len(C))[:, None], order][:, -1]  # k_p-th neighbour distance
    reach = np.maximum(kd[order], Dp[np.arange(len(C))[:, None], order])
    if counts is None:
        mean_reach = reach.mean(axis=1)
    else:
        w = counts[order]
        mean_reach = (reach * w).sum(axis=1) / (w.sum(axis=1) + eps)
    LRD = 1.0 / (mean_reach + eps)
    return order, kd, LRD


def _plof(Dq, kd, LRD, k_q, counts=None):
    """Proto-LOF score for one query-prototype distance row Dq (float).
    With counts, both factors are weighted by the cluster sizes of the k_q
    nearest prototypes (nearest-by-distance selection is unchanged)."""
    idx = np.argpartition(Dq, k_q - 1)[:k_q]
    reach = np.maximum(kd[idx], Dq[idx])
    if counts is None:
        return LRD[idx].mean() * (reach.sum() + 1e-9) / k_q
    w = counts[idx]
    return ((LRD[idx] * w).sum() / (w.sum() + 1e-9)
            * (reach * w).sum() / (w.sum() + 1e-9))


class UGLAD:
    """Full float reference model + calibration."""

    def __init__(self, D=32, K=32, nu=0.05, k_p=None, k_q=5, seed=0, weighted=False):
        self.D, self.K, self.nu, self.k_q = D, K, nu, k_q
        self.k_p = k_p
        self.seed = seed
        self.weighted = weighted

    def fit(self, X):
        X = np.ascontiguousarray(X, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mu_) / self.sd_
        self.Xs_ = Xs
        # --- global branch: RFF + exact linear OC-SVM (host-side training)
        g = _median_gamma(Xs, self.seed)
        rng = np.random.default_rng(self.seed)
        self.W_ = rng.normal(0, np.sqrt(g), size=(Xs.shape[1], self.D))
        self.b_ = rng.uniform(0, 2 * np.pi, self.D)
        Z = self._rff(Xs)
        svm = OneClassSVM(kernel="linear", nu=self.nu).fit(Z)
        self.w_ = svm.coef_.ravel()
        self.rho_ = float(svm.intercept_[0])
        # --- local branch
        self.K_ = min(self.K, max(4, len(Xs) // 4))
        self.k_p_ = self.k_p or max(5, self.K_ // 8)
        self.k_p_ = max(1, min(self.k_p_, self.K_ - 1))   # need k_p < K valid neighbours
        km = KMeans(self.K_, n_init=4, random_state=self.seed).fit(Xs)
        self.C_ = km.cluster_centers_
        self.counts_ = np.bincount(km.labels_, minlength=len(self.C_)).astype(float)
        self.order_, self.kd_, self.LRD_ = _proto_tables(
            self.C_, self.k_p_, counts=self.counts_ if self.weighted else None)
        # --- calibration: ECDFs of anomaly scores on training normals
        self.calG_ = np.sort(-(Z @ self.w_))
        self.calL_ = np.sort(self._plof_rows(Xs))
        return self

    def _rff(self, Xs):
        return np.sqrt(2.0 / self.D) * np.cos(Xs @ self.W_ + self.b_)

    def _plof_rows(self, Xs):
        return np.array([_plof(np.sqrt(np.sum((self.C_ - x) ** 2, 1) + 1e-9),
                               self.kd_, self.LRD_, self.k_q) for x in Xs])

    # scores: higher = more anomalous
    def score_global(self, X):
        Xs = (np.atleast_2d(X) - self.mu_) / self.sd_
        return -(self._rff(Xs) @ self.w_)

    def score_local(self, X):
        Xs = (np.atleast_2d(X) - self.mu_) / self.sd_
        return self._plof_rows(Xs)

    def _u(self, s, cal):
        """F(s): fraction of normal training scores at or below s. Larger = more anomalous."""
        return np.searchsorted(cal, s, side="right") / len(cal)

    def scores_calibrated(self, X):
        return (self._u(self.score_global(X), self.calG_),
                self._u(self.score_local(X), self.calL_))

    def score(self, X, fusion="max"):
        uG, uL = self.scores_calibrated(X)
        if fusion == "max":
            return np.maximum(uG, uL)
        if fusion == "mean":
            return 0.5 * (uG + uL)
        return uG if fusion == "global" else uL

    def model_bytes(self):
        # float32 blocks: scales(2d) + W(dD) + b(D) + w(D) + C(Kd) + kd/LRD(2K)
        # + calibration(126) as floats; neighbour order (K*k_p) as int32
        d = self.Xs_.shape[1]
        return 4 * (2 * d + d * self.D + 2 * self.D + self.K_ * d + 2 * self.K_ + 126) \
               + 4 * self.K_ * self.k_p_

    def macs(self):
        d = self.Xs_.shape[1]
        return d * self.D + self.D + self.K_ * d + self.K_


# ----------------------------------------------------------------------------- int8 model
def _buckets(s, n_buckets):
    return np.round(np.quantile(np.sort(s),
                    np.linspace(0, 1, n_buckets + 1)[1:-1])).astype(np.int64)


class UGLADQuant:
    """Integer-only simulation of the deployed path (mirrors embedded/uglad.c)."""

    def __init__(self, m: UGLAD, n_buckets=64):
        self.D, self.k_q, self.n_buckets = m.D, m.k_q, n_buckets
        d = m.Xs_.shape[1]
        # ---- global branch quantization
        self.sx_ = np.maximum(np.abs(m.Xs_).max(0), 1e-6) / 127.0
        Xq = np.clip(np.round(m.Xs_ / self.sx_), -127, 127).astype(np.int32)
        Wf = m.W_ * self.sx_[:, None]                     # fold per-feature scales
        self.sW_ = np.abs(Wf).max() / 127.0
        Wq = np.clip(np.round(Wf / self.sW_), -127, 127).astype(np.int32)
        self.sbar_ = self.sx_.mean()
        rate = self.sW_ * 256.0 / (2 * np.pi)   # per-feature scales already folded into Wf
        self.shift_ = int(np.floor(np.log2(1.0 / rate)))
        self.mult_ = int(np.round(rate * 2.0 ** self.shift_))
        self.bidx_ = np.mod(np.round(m.b_ / (2 * np.pi) * 256).astype(int), 256)
        self.Wq_, self.Xq_train_ = Wq, Xq.astype(np.int8)
        # sign folded into wq so the int dot product is already the anomaly score
        self.wq_ = np.clip(np.round(-m.w_ / (np.abs(m.w_).max() / 127.0)),
                           -127, 127).astype(np.int32)
        self.sG_cal_tr_ = self._score_global_int(Xq)
        # ---- local branch quantization (prototypes use SAME per-feature scales)
        Cq = np.clip(np.round(m.C_ / self.sx_), -127, 127).astype(np.int32)
        self.Cq_ = Cq.astype(np.int8)
        Dq = np.floor(np.sqrt(np.sum((Cq[:, None] - Cq[None]) ** 2, 2))).astype(np.int64)
        np.fill_diagonal(Dq, 2 ** 20)
        self.k_p_ = m.k_p_
        self.weighted = getattr(m, "weighted", False)
        self.wcnt_ = (np.clip(np.round(getattr(m, "counts_", None)), 1, 2 ** 31 - 1)
                      .astype(np.int64) if self.weighted else None)
        order = np.argsort(Dq, 1)[:, :self.k_p_]
        self.kdq_ = np.maximum(Dq[np.arange(len(Cq))[:, None], order][:, -1], 1)
        reach = np.maximum(self.kdq_[order], Dq[np.arange(len(Cq))[:, None], order])
        if self.weighted:
            w_o = self.wcnt_[order]
            LRD = 1.0 / ((reach * w_o).sum(1) / (w_o.sum(1) + 1e-9) + 1e-9)
        else:
            LRD = 1.0 / (reach.mean(1) + 1e-9)
        rs = 32767.0 / LRD.max()
        self.rec_ = np.clip(np.round(LRD * rs), 1, 32767).astype(np.int64)
        self.sL_cal_tr_ = self._score_local_int(Xq)
        # ---- calibration: bucket thresholds from train integer scores
        self.thG_ = _buckets(self.sG_cal_tr_, self.n_buckets)
        self.thL_ = _buckets(self.sL_cal_tr_, self.n_buckets)
        self._m = m

    def recalibrate(self, X):
        """Recompute calibration buckets on new (e.g. post-drift) normal data."""
        Xq = self._q(X)
        self.thG_ = _buckets(self._score_global_int(Xq), self.n_buckets)
        self.thL_ = _buckets(self._score_local_int(Xq), self.n_buckets)

    def _score_global_int(self, Xq):
        acc = Xq.astype(np.int64) @ self.Wq_.astype(np.int64)          # (n,D)
        idx = np.mod(((acc * self.mult_) >> self.shift_) + self.bidx_, 256)
        return COS_LUT[idx] @ self.wq_                                 # int64 anomaly score

    def _score_local_int(self, Xq):
        Dq = np.floor(np.sqrt(
            np.sum((Xq.astype(np.int64)[:, None, :] - self.Cq_.astype(np.int64)[None]) ** 2, 2)
        )).astype(np.int64)
        out = np.empty(len(Xq), np.int64)
        kq = self.k_q
        for i in range(len(Xq)):
            # deterministic top-kq: ascending prototype index, strict '<' ties -
            # identical to the embedded C insertion selection
            bd = np.full(kq, np.iinfo(np.int64).max)
            bi = np.full(kq, -1, dtype=int)
            for k in range(len(Dq[i])):
                d = max(int(Dq[i][k]), 1)
                if d < bd[kq - 1]:
                    p = kq - 1
                    while p > 0 and bd[p - 1] > d:
                        bd[p], bi[p] = bd[p - 1], bi[p - 1]
                        p -= 1
                    bd[p], bi[p] = d, k
            reach = np.maximum(self.kdq_[bi], bd)
            if self.weighted:
                w = self.wcnt_[bi]
                A = int((self.rec_[bi] * w).sum())
                B = int((reach * w).sum())
                W = int(w.sum())
                # mirror the float score (A/W)*(B/W); integer division keeps it exact
                out[i] = (A * 4096 // W) * (B * 4096 // W)
            else:
                out[i] = int(self.rec_[bi].sum()) * int(reach.sum())
        return out

    def _q(self, X):
        Xs = (np.atleast_2d(X) - self._m.mu_) / self._m.sd_
        return np.clip(np.round(Xs / self.sx_), -127, 127).astype(np.int64)

    def branch_scores(self, X):
        Xq = self._q(X)
        sG = self._score_global_int(Xq)
        sL = self._score_local_int(Xq)
        uG = np.searchsorted(self.thG_, sG, side="right")   # bucket 0..32, larger = anomalous
        uL = np.searchsorted(self.thL_, sL, side="right")
        return uG, uL

    def score(self, X):
        uG, uL = self.branch_scores(X)
        return np.maximum(uG, uL)

    def model_bytes(self):
        # exact bytes of the generated header: Wq(dD) + bidx(D) + wq(D)
        # + mult/shift(8) + sx(3d: int16 mantissa + int8 exponent) + Cq(Kd)
        # + kdq(2K) + rec(2K) + LUT(512) + th(504)
        d = self.Wq_.shape[0]
        K = self.Cq_.shape[0]
        extra = 4 * K if self.weighted else 0
        return d * self.D + K * d + 2 * self.D + 3 * d + 4 * K + 8 + 512 + 504 + extra

    def macs(self):
        d = self.Wq_.shape[0]
        return d * self.D + self.D + self.Cq_.shape[0] * d


# ----------------------------------------------------------------------------- streaming
class UGLADStream:
    """Wraps a fitted UGLAD and maintains the prototype set with absorb/spawn/merge."""

    def __init__(self, m: UGLAD, K_max=None, beta=2.0, r_min=0.05):
        self.m = m
        self.K_max = K_max or 2 * m.K_
        self.beta = beta
        self.r_min = r_min
        self.counts_ = np.ones(len(m.C_))
        lab = np.argmin(np.sum((m.Xs_[:, None] - m.C_[None]) ** 2, 2), axis=1)
        r = np.array([np.sqrt(np.mean(np.sum((m.Xs_[lab == j] - m.C_[j]) ** 2, 1)) + 1e-9)
                      if np.any(lab == j) else self.r_min for j in range(len(m.C_))])
        self.r_ = np.maximum(r, self.r_min)
        self._refresh()

    def _refresh(self):
        self.order_, self.kd_, self.LRD_ = _proto_tables(
            self.m.C_, self.m.k_p_, counts=self.m.counts_ if self.m.weighted else None)
        self.m.order_, self.m.kd_, self.m.LRD_ = self.order_, self.kd_, self.LRD_

    def observe(self, x):
        """Feed one normal window (standardized internally). Returns action."""
        m = self.m
        xs = (x - m.mu_) / m.sd_
        d = np.sqrt(np.sum((m.C_ - xs) ** 2, 1) + 1e-9)
        j = int(np.argmin(d))
        if d[j] <= self.beta * self.r_[j]:                     # absorb
            n = self.counts_[j]
            m.C_[j] += (xs - m.C_[j]) / (n + 1)
            self.r_[j] = np.sqrt((self.r_[j] ** 2 * n + d[j] ** 2) / (n + 1))
            self.counts_[j] += 1
            return "absorb"
        if len(m.C_) < self.K_max:                             # spawn
            m.C_ = np.vstack([m.C_, xs])
            self.r_ = np.append(self.r_, self.r_min)
            self.counts_ = np.append(self.counts_, 1.0)
            self._refresh()
            return "spawn"
        # merge: scale-aware - pair minimizing ||c_a - c_b|| / (r_a + r_b)
        C = m.C_
        P = np.sum(C * C, 1)
        D2 = np.maximum(P[:, None] + P[None] - 2 * C @ C.T, 0)
        np.fill_diagonal(D2, np.inf)
        num = np.sqrt(D2)
        den = self.r_[:, None] + self.r_[None] + 1e-9
        a, b_ = np.unravel_index(np.argmin(num / den), D2.shape)
        n = self.counts_[a] + self.counts_[b_]
        C[a] = (C[a] * self.counts_[a] + C[b_] * self.counts_[b_]) / n
        self.r_[a] = max(self.r_[a], self.r_[b_])
        self.counts_[a] = n
        m.C_ = np.delete(C, b_, axis=0)
        self.r_ = np.delete(self.r_, b_)
        self.counts_ = np.delete(self.counts_, b_)
        self._refresh()
        return "merge"


# ----------------------------------------------------------------------------- metrics
def auroc(scores, y):
    scores, y = np.asarray(scores, float), np.asarray(y).astype(int)
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    s_sorted, counts = np.unique(all_s, return_counts=True)
    for v, c in zip(s_sorted, counts):
        if c > 1:
            ranks[all_s == v] = ranks[all_s == v].mean()
    r_pos = ranks[:len(pos)].sum()
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def aupr(scores, y):
    from sklearn.metrics import average_precision_score
    return average_precision_score(y, np.asarray(scores, float))


def tpr_at_train_ecdf(train_scores, test_scores, y, q=0.995):
    thr = np.quantile(train_scores, q)
    y = np.asarray(y).astype(int)
    fpr = float((test_scores[y == 0] > thr).mean()) if np.any(y == 0) else float("nan")
    tpr = float((test_scores[y == 1] > thr).mean()) if np.any(y == 1) else float("nan")
    return tpr, fpr
