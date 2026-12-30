"""Synthetic drift study: three drift types, with baselines.

Drift scenarios (all start from the paper's 25 Hz machine):
  S1 freq-step : shaft 25 -> 31 Hz, amplitude x1.2   (the paper's case)
  S2 load-step : amplitude x1.5, frequency unchanged
  S3 gradual   : shaft 25 -> 31 Hz over the 1200 streamed windows

Methods (all start from the same pre-drift model):
  static      : muGLAD int8, thresholds frozen pre-drift
  stream      : muGLAD absorb/spawn/merge (K_max 48) + recalibration on buffer
  re-standard : running mean/std update, model transformed, recalibrated
  refit-250   : full retrain on the buffer every 250 windows (host cost)
  online km   : k-means centroids with the same absorb/merge cap + calibrated
                distance thresholds

Every method sees the same 1200 streamed normal windows and is evaluated on
300 post-drift normal windows (FPR) and 150 bearing-fault windows at the new
regime (TPR), at the 99% quantile of its own scores on the last 300 streamed
normals (equal-threshold rule for all methods). 3 seeds; mean +- std.
"""
import time
import numpy as np
import pandas as pd

import uglad as U
from common import auroc, cal_buckets, u_of

FS, W, FR0 = 2000, 512, 25.0
T = np.arange(W) / FS
RNG = np.random.default_rng(0)


def set_seed(s):
    global RNG
    RNG = np.random.default_rng(1000 + s)


def normal_win(fr=FR0, amp=1.0):
    ph = RNG.uniform(0, 2 * np.pi, 3)
    a = amp * (1.0 + RNG.normal(0, 0.1))
    x = a * (0.8 * np.sin(2 * np.pi * fr * T + ph[0])
             + 0.35 * np.sin(2 * np.pi * 2 * fr * T + ph[1])
             + 0.2 * np.sin(2 * np.pi * 3 * fr * T + ph[2]))
    return x + RNG.normal(0, 0.15, W)


def fault_win(fr=FR0, amp=1.0, sev=1.0):
    x = normal_win(fr, amp)
    ph = RNG.uniform(0, 2 * np.pi)
    tau, fbpfo, fres = 0.012, 87.0, 700.0
    for t0 in np.arange(RNG.uniform(0, 1 / fbpfo), W / FS, 1 / fbpfo):
        msk = T >= t0
        x[msk] += sev * np.exp(-(T[msk] - t0) / tau) * np.sin(2 * np.pi * fres * (T[msk] - t0) + ph)
    return x + RNG.normal(0, 0.15, W)


def feats(n, **kw):
    return np.array([U.window_features(normal_win(**kw), FS, 10, 1000) for _ in range(n)])


def feats_fault(n, **kw):
    return np.array([U.window_features(fault_win(**kw), FS, 10, 1000) for _ in range(n)])


def s3_params(i, n_stream=1200):
    return dict(fr=25.0 + 6.0 * min(1.0, i / n_stream), amp=1.2)


def pretrain(Xtr, seed):
    m = U.UGLAD(D=32, K=32, nu=0.05, seed=seed).fit(Xtr)
    q = U.UGLADQuant(m)
    return m, q


def recal(m, X_buf):
    """Full int8 recalibration of a (possibly updated) model on normal buffer."""
    m.calL_ = np.sort(m.score_local(X_buf))
    q = U.UGLADQuant(m)
    q.thG_ = cal_buckets(q._score_global_int(q._q(X_buf)), 64)
    q.thL_ = cal_buckets(q._score_local_int(q._q(X_buf)), 64)
    return q


class ReStandard:
    """Running mean/std on raw features; the model is transformed into the new
    standardization and recalibrated on the recent normal buffer."""

    def __init__(self, m):
        self.mu, self.sd = m.mu_.copy(), m.sd_.copy()
        self.n = 0.0
        self.M = np.zeros_like(self.mu)
        self.S = np.zeros_like(self.mu)
        self.m = m

    def observe(self, x_raw, buf):
        self.n += 1
        self.M += x_raw
        self.S += x_raw * x_raw
        if self.n < 100:
            return None
        mu_new = self.M / self.n
        sd_new = np.sqrt(np.maximum(self.S / self.n - mu_new ** 2, 1e-9)) + 1e-9
        if np.allclose(mu_new, self.mu, atol=1e-2) and np.allclose(sd_new, self.sd, rtol=2e-2):
            return None
        m = self.m
        C_raw = m.C_ * m.sd_ + m.mu_
        Xs_raw = m.Xs_ * m.sd_ + m.mu_
        m.mu_, m.sd_ = mu_new, sd_new
        m.C_ = (C_raw - mu_new) / sd_new
        m.Xs_ = (Xs_raw - mu_new) / sd_new
        self.mu, self.sd = mu_new, sd_new
        if len(buf) >= 150:
            return recal(m, np.array(buf[-400:]))
        return None


class OnlineKMeans:
    """k-means centroids maintained with the same absorb/spawn/merge rule."""

    def __init__(self, m, K_max=48, beta=1.6, r_min=0.05):
        self.C = m.C_.copy()
        lab = np.argmin(np.sum((m.Xs_[:, None] - self.C[None]) ** 2, 2), axis=1)
        r = np.array([np.sqrt(np.mean(np.sum((m.Xs_[lab == j] - self.C[j]) ** 2, 1)) + 1e-9)
                      if np.any(lab == j) else r_min for j in range(len(self.C))])
        self.r = np.maximum(r, r_min)
        self.counts = np.ones(len(self.C))
        self.K_max, self.beta = K_max, beta

    def observe(self, x):
        d = np.sqrt(np.sum((self.C - x) ** 2, 1) + 1e-9)
        j = int(np.argmin(d))
        if d[j] <= self.beta * self.r[j]:
            n = self.counts[j]
            self.C[j] += (x - self.C[j]) / (n + 1)
            self.r[j] = np.sqrt((self.r[j] ** 2 * n + d[j] ** 2) / (n + 1))
            self.counts[j] += 1
            return "absorb"
        if len(self.C) < self.K_max:
            self.C = np.vstack([self.C, x])
            self.r = np.append(self.r, 0.05)
            self.counts = np.append(self.counts, 1.0)
            return "spawn"
        P = np.sum(self.C * self.C, 1)
        D2 = np.maximum(P[:, None] + P[None] - 2 * self.C @ self.C.T, 0)
        np.fill_diagonal(D2, np.inf)
        a, b = np.unravel_index(
            np.argmin(np.sqrt(D2) / (self.r[:, None] + self.r[None] + 1e-9)), D2.shape)
        n = self.counts[a] + self.counts[b]
        self.C[a] = (self.C[a] * self.counts[a] + self.C[b] * self.counts[b]) / n
        self.r[a] = max(self.r[a], self.r[b]); self.counts[a] = n
        self.C = np.delete(self.C, b, axis=0)
        self.r = np.delete(self.r, b); self.counts = np.delete(self.counts, b)
        return "merge"

    def dist(self, X):
        Xq = np.clip(np.round(X), -127, 127)
        return np.sqrt(((Xq[:, None, :] - np.round(self.C)[None]) ** 2).sum(2).min(1))


def run_scenario(name, stream_kw, post_kw, fault_kw, Xtr, seed):
    t0 = time.time()
    m0, q0 = pretrain(Xtr, seed)
    X_stream = np.array([U.window_features(
        normal_win(**(stream_kw(i) if callable(stream_kw) else stream_kw)), FS, 10, 1000)
        for i in range(1200)])
    X_post_n = feats(300, **post_kw)
    X_post_a = feats_fault(150, **fault_kw)
    y_post = np.r_[np.zeros(300), np.ones(150)]
    X_post = np.vstack([X_post_n, X_post_a])
    res = {}

    def finalize(sc_n, sc_a):
        thr = np.quantile(sc_n, 0.99)
        return (float((sc_n >= thr).mean()), float((sc_a >= thr).mean()),
                auroc(np.r_[sc_n, sc_a], y_post))

    # 1. static
    res["static"] = finalize(q0.score(X_post_n), q0.score(X_post_a))

    # 2. muGLAD stream
    m2, _ = pretrain(Xtr, seed)
    st = U.UGLADStream(m2, K_max=48)
    for x in X_stream:
        st.observe(x)
    q2 = recal(m2, X_stream[-400:])
    res["stream"] = finalize(q2.score(X_post_n), q2.score(X_post_a))

    # 3. re-standardization
    m3, _ = pretrain(Xtr, seed)
    rs = ReStandard(m3)
    buf = []
    q3 = None
    for x in X_stream:
        buf.append(x)
        qq = rs.observe(x, buf)
        if qq is not None:
            q3 = qq
    if q3 is None:
        q3 = recal(m3, np.array(buf[-400:]))
    res["re-standard"] = finalize(q3.score(X_post_n), q3.score(X_post_a))

    # 4. periodic refit (host-side)
    m4, _ = pretrain(Xtr, seed)
    buf4, q4 = [], None
    for i, x in enumerate(X_stream):
        buf4.append(x)
        if (i + 1) % 250 == 0 and len(buf4) >= 200:
            m4 = U.UGLAD(D=32, K=32, nu=0.05, seed=seed).fit(np.array(buf4))
            q4 = None
    q4 = recal(m4, np.array(buf4[-400:]))
    res["refit-250"] = finalize(q4.score(X_post_n), q4.score(X_post_a))

    # 5. online k-means (same maintenance rule, distance + calibration)
    m5, _ = pretrain(Xtr, seed)
    okm = OnlineKMeans(m5)
    for x in X_stream:
        okm.observe(x)
    th = cal_buckets(okm.dist(X_stream[-400:]), 64)
    res["online k-means"] = finalize(u_of(okm.dist(X_post_n), th),
                                     u_of(okm.dist(X_post_a), th))

    print(f"  {name} seed {seed} ({time.time()-t0:.0f}s): " +
          " | ".join(f"{k} {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}" for k, v in res.items()))
    return res


rows = []
for seed in [0, 1, 2]:
    set_seed(seed)
    Xtr = feats(600, fr=FR0, amp=1.0)
    scenarios = [
        ("S1 freq-step", dict(fr=31.0, amp=1.2), dict(fr=31.0, amp=1.2),
         dict(fr=31.0, amp=1.2, sev=1.2)),
        ("S2 load-step", dict(fr=25.0, amp=1.5), dict(fr=25.0, amp=1.5),
         dict(fr=25.0, amp=1.5, sev=1.5)),
        ("S3 gradual", lambda i: s3_params(i), dict(fr=31.0, amp=1.2),
         dict(fr=31.0, amp=1.2, sev=1.2)),
    ]
    for name, skw, pkw, fkw in scenarios:
        r = run_scenario(name, skw, pkw, fkw, Xtr, seed)
        for meth, (fpr, tpr, au) in r.items():
            rows.append(dict(scenario=name, seed=seed, method=meth,
                             fpr=round(fpr, 4), tpr=round(tpr, 4), auroc=round(au, 4)))

df = pd.DataFrame(rows)
df.to_csv("../results/drift.csv", index=False)
agg = df.groupby(["scenario", "method"]).agg(
    fpr_mean=("fpr", "mean"), fpr_std=("fpr", "std"),
    tpr_mean=("tpr", "mean"), tpr_std=("tpr", "std"),
    auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std")).round(4)
agg.to_csv("../results/drift_summary.csv")
pd.set_option("display.width", 220)
print(agg.to_string())
