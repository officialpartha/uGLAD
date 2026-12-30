"""Integer specification of the on-device stream update (absorb/spawn/merge +
recalibration). This is the Python mirror of embedded/uglad_stream.c: same
integer arithmetic, same floor divisions, same rounding. The C code is
validated against this file window-by-window on the CWRU load-change sequence.

Domain: int8 model domain (standardized features scaled by 1/sx), Q8 fixed
point for centroids/radii/distances, Q15 for the 1/LRD table.
"""
import numpy as np


def isqrt32(n):
    return int(np.sqrt(np.int64(n))) if n > 0 else 0


def fdiv(a, b):
    return int(np.floor(a / b))


def refresh_tables(cent, kd, rec):
    K = len(cent)
    C = np.asarray(cent, dtype=np.int64)
    for i in range(K):
        d2 = ((C - C[i]) ** 2).sum(1)
        dall = np.array([isqrt32(v) if j != i else 2 ** 31 - 1 for j, v in enumerate(d2)])
        idx = np.argsort(dall, kind="stable")[:5]
        kdi = int(dall[idx[-1]])
        kd[i] = kdi
        sum_reach = int(np.maximum(kdi, dall[idx]).sum())
        rec[i] = (32767 * 5 + sum_reach // 2) // sum_reach


class IntStream:
    def __init__(self, Cq, kdq, rec):
        self.cent = (np.asarray(Cq, dtype=np.int64) << 8).tolist()
        self.rad = [(int(k) << 8) for k in kdq]
        self.cnt = [1] * len(Cq)
        self.kd = [(int(k) << 8) for k in kdq]
        self.rec = [int(r) for r in rec]
        self.K = len(Cq)
        self.bufG, self.bufL = [], []
        self.thG = self.thL = None

    def _isqrt(self, v):
        return isqrt32(v)

    def observe(self, xq):
        xq8 = [int(v) << 8 for v in xq]
        best, bd = 0, None
        for k in range(self.K):
            d2 = sum((xq8[j] - self.cent[k][j]) ** 2 for j in range(len(xq8)))
            d = self._isqrt(d2)
            if bd is None or d < bd:
                bd, best = d, k
        be = [xq8[j] - self.cent[best][j] for j in range(len(xq8))]
        if bd <= (self.rad[best] << 1):                      # absorb
            n = self.cnt[best]
            for j in range(len(be)):
                self.cent[best][j] += fdiv(be[j], n + 1)
            r2 = self.rad[best] ** 2 * n + bd * bd
            self.rad[best] = self._isqrt(fdiv(r2, n + 1))
            self.cnt[best] += 1
            return 0
        if self.K < 48:                                      # spawn
            self.cent.append(list(xq8))
            self.rad.append(474)
            self.cnt.append(1)
            self.K += 1
            self.kd = [0] * self.K
            self.rec = [0] * self.K
            refresh_tables(self.cent, self.kd, self.rec)
            return 1
        a, b, bn, bd_ = 0, 1, 1 << 62, 1                           # merge
        for i in range(self.K):
            for j in range(i + 1, self.K):
                d2 = sum((self.cent[i][l] - self.cent[j][l]) ** 2 for l in range(len(xq8)))
                num = self._isqrt(d2)
                den = self.rad[i] + self.rad[j] + 1
                if num * bd_ < bn * den:
                    bn, bd_ = num, den
                    a, b = i, j
        na, nb = self.cnt[a], self.cnt[b]
        for j in range(len(be)):
            self.cent[a][j] = fdiv(self.cent[a][j] * na + self.cent[b][j] * nb, na + nb)
        self.rad[a] = max(self.rad[a], self.rad[b])
        self.cnt[a] = na + nb
        del self.cent[b], self.rad[b], self.cnt[b]
        self.K -= 1
        self.kd = [0] * self.K
        self.rec = [0] * self.K
        refresh_tables(self.cent, self.kd, self.rec)
        return 2

    def recalibrate(self):
        sg = np.sort(np.asarray(self.bufG, dtype=np.int64))
        sl = np.sort(np.asarray(self.bufL, dtype=np.int64))
        n = len(sg)
        pos = np.ceil((np.arange(1, 64) * n) / 64).astype(int) - 1
        pos = np.clip(pos, 0, n - 1)
        self.thG = sg[pos]
        self.thL = sl[pos]

    def local(self, xq):
        xq8 = [int(v) << 8 for v in xq]
        d = []
        for k in range(self.K):
            d2 = sum((xq8[j] - self.cent[k][j]) ** 2 for j in range(len(xq8)))
            d.append(self._isqrt(d2))
        bi = list(np.argsort(d, kind="stable")[:5])
        sum_reach = sum(max(d[b], self.kd[b]) for b in bi)
        sum_rec = sum(self.rec[b] for b in bi)
        return sum_rec * sum_reach

    def score(self, xq, sg):
        """calibrated fused rank with the post-update tables; sg = global int score"""
        ug = int(np.searchsorted(self.thG, sg, side="right"))
        ul = int(np.searchsorted(self.thL, self.local(xq), side="right"))
        return max(ug, ul)
