/* uglad_stream.c - integer absorb/spawn/merge prototype update.
 * Python reference: python/uglad_stream_int.py (same integer arithmetic,
 * validated window-by-window on the CWRU load-change sequence).
 */
#include "uglad_stream.h"

static int32_t isqrt32(int64_t n)
{
    int64_t x = n, c = 0, d = 1LL << 62;
    while (d > x) d >>= 2;
    while (d) {
        if (x >= c + d) { x -= c + d; c = (c >> 1) + d; }
        else c >>= 1;
        d >>= 2;
    }
    return (int32_t)c;
}

static int64_t fdiv(int64_t a, int64_t b)   /* floor division, b > 0 */
{
    int64_t q = a / b;
    if (a % b != 0 && a < 0) q--;
    return q;
}

void uglad_stream_init(uglad_stream_t *st)
{
    st->K = UGLAD_K;
    for (int k = 0; k < UGLAD_K; k++) {
        for (int j = 0; j < UGLAD_D; j++)
            st->cent[k][j] = (int16_t)((int32_t)uglad_Cq[k * UGLAD_D + j] << 8);
        st->cnt[k] = 1;
        st->rad[k] = ((int32_t)uglad_kdq[k]) << 8;   /* ~ kd/2 in Q8 */
    }
    st->nbuf = 0;
    /* initial tables = the shipped model tables */
    for (int k = 0; k < UGLAD_K; k++) {
        st->kd[k] = ((int32_t)uglad_kdq[k]) << 8;
        st->rec[k] = uglad_rec[k];
    }
}

static void refresh_tables(uglad_stream_t *st)
{
    int K = st->K;
    int32_t pd[UGLAD_SMAX];
    int idx[UGLAD_KP];
    for (int i = 0; i < K; i++) {
        /* distances to all prototypes (Q8) */
        int32_t dall[UGLAD_SMAX];
        for (int j = 0; j < K; j++) {
            if (j == i) { dall[j] = INT32_MAX; continue; }
            int64_t d2 = 0;
            for (int l = 0; l < UGLAD_D; l++) {
                int32_t e = (int32_t)st->cent[i][l] - (int32_t)st->cent[j][l];
                d2 += (int64_t)e * e;
            }
            dall[j] = isqrt32(d2);
        }
        /* indices of the k_p nearest (insertion select) */
        int n = 0;
        for (int j = 0; j < K; j++) {
            if (n < UGLAD_KP) {
                int p = n++;
                while (p > 0 && dall[idx[p - 1]] > dall[j]) { idx[p] = idx[p - 1]; p--; }
                idx[p] = j;
            } else if (dall[j] < dall[idx[UGLAD_KP - 1]]) {
                int p = UGLAD_KP - 1;
                while (p > 0 && dall[idx[p - 1]] > dall[j]) { idx[p] = idx[p - 1]; p--; }
                idx[p] = j;
            }
        }
        int32_t kdi = dall[idx[UGLAD_KP - 1]];
        st->kd[i] = kdi;
        int64_t sum_reach = 0;
        for (int t = 0; t < UGLAD_KP; t++) {
            int32_t r = kdi > dall[idx[t]] ? kdi : dall[idx[t]];
            sum_reach += r;
        }
        /* rec = round(32767 * KP / sum_reach) */
        st->rec[i] = (int32_t)((int64_t)(32767 * UGLAD_KP + sum_reach / 2) / sum_reach);
    }
    (void)pd;
}

int uglad_stream_observe(uglad_stream_t *st, const int8_t *xq)
{
    /* nearest prototype (Q8) */
    int best = 0;
    int32_t bd = INT32_MAX;
    int32_t be[UGLAD_D];
    for (int k = 0; k < st->K; k++) {
        int64_t d2 = 0;
        for (int j = 0; j < UGLAD_D; j++) {
            int32_t e = ((int32_t)xq[j] << 8) - (int32_t)st->cent[k][j];
            d2 += (int64_t)e * e;
        }
        int32_t d = isqrt32(d2);
        if (d < bd) { bd = d; best = k; }
    }
    for (int j = 0; j < UGLAD_D; j++)
        be[j] = ((int32_t)xq[j] << 8) - (int32_t)st->cent[best][j];

    if (bd <= (st->rad[best] << 1)) {                    /* absorb (beta = 2) */
        int64_t n = st->cnt[best];
        for (int j = 0; j < UGLAD_D; j++)
            st->cent[best][j] += (int16_t)fdiv((int64_t)be[j], n + 1);
        int64_t r2 = ((int64_t)st->rad[best] * st->rad[best] * n + (int64_t)bd * bd);
        st->rad[best] = isqrt32(fdiv(r2, n + 1));
        st->cnt[best] += 1;
        return 0;
    }
    if (st->K < UGLAD_SMAX) {                            /* spawn */
        for (int j = 0; j < UGLAD_D; j++)
            st->cent[st->K][j] = (int16_t)((int32_t)xq[j] << 8);
        st->rad[st->K] = UGLAD_RMIN;
        st->cnt[st->K] = 1;
        st->K++;
        refresh_tables(st);
        return 1;
    }
    /* merge: pair minimising d(a,b) / (r(a) + r(b)), exact via cross-multiplication */
    int a = 0, b = 1;
    {
        int64_t best_num = INT64_MAX, best_den = 1;
        for (int i = 0; i < st->K; i++)
            for (int j = i + 1; j < st->K; j++) {
                int64_t d2 = 0;
                for (int l = 0; l < UGLAD_D; l++) {
                    int32_t e = (int32_t)st->cent[i][l] - (int32_t)st->cent[j][l];
                    d2 += (int64_t)e * e;
                }
                int64_t num = isqrt32(d2);
                int64_t den = (int64_t)st->rad[i] + st->rad[j] + 1;
                if (num * best_den < best_num * den) { best_num = num; best_den = den; a = i; b = j; }
            }
    }
    {
        int64_t na = st->cnt[a], nb = st->cnt[b];
        for (int j = 0; j < UGLAD_D; j++)
            st->cent[a][j] = (int16_t)fdiv((int64_t)st->cent[a][j] * na + (int64_t)st->cent[b][j] * nb,
                                           na + nb);
        st->rad[a] = st->rad[a] > st->rad[b] ? st->rad[a] : st->rad[b];
        st->cnt[a] = (int32_t)(na + nb);
    }
    for (int k = b; k < st->K - 1; k++) {                /* delete b */
        for (int j = 0; j < UGLAD_D; j++) st->cent[k][j] = st->cent[k + 1][j];
        st->rad[k] = st->rad[k + 1];
        st->cnt[k] = st->cnt[k + 1];
    }
    st->K--;
    refresh_tables(st);
    return 2;
}

void uglad_stream_recalibrate(uglad_stream_t *st)
{
    /* insertion sort of the buffers (nbuf <= 256) */
    static int32_t sg[UGLAD_SBUF];
    static int64_t sl[UGLAD_SBUF];
    int n = st->nbuf;
    for (int i = 0; i < n; i++) { sg[i] = st->bufG[i]; sl[i] = st->bufL[i]; }
    for (int i = 1; i < n; i++) {                      /* independent sorts */
        int32_t vg = sg[i]; int j = i - 1;
        while (j >= 0 && sg[j] > vg) { sg[j + 1] = sg[j]; j--; }
        sg[j + 1] = vg;
    }
    for (int i = 1; i < n; i++) {
        int64_t vl = sl[i]; int j = i - 1;
        while (j >= 0 && sl[j] > vl) { sl[j + 1] = sl[j]; j--; }
        sl[j + 1] = vl;
    }
    for (int t = 0; t < UGLAD_NB - 1; t++) {
        /* quantile position matching numpy: q = (t+1)/64, index = ceil(q*n)-1 */
        int64_t num = (int64_t)(t + 1) * n;
        int pos = (int)((num + 63) / 64) - 1;
        if (pos < 0) pos = 0;
        if (pos > n - 1) pos = n - 1;
        st->thG[t] = sg[pos];
        st->thL[t] = sl[pos];
    }
}

int64_t uglad_stream_local(const uglad_stream_t *st, const int8_t *xq)
{
    int32_t bd[UGLAD_KQ];
    int bi[UGLAD_KQ];
    int n = 0;
    for (int k = 0; k < st->K; k++) {
        int64_t d2 = 0;
        for (int j = 0; j < UGLAD_D; j++) {
            int32_t e = ((int32_t)xq[j] << 8) - (int32_t)st->cent[k][j];
            d2 += (int64_t)e * e;
        }
        int32_t d = isqrt32(d2);
        if (n < UGLAD_KQ) {
            int p = n++;
            while (p > 0 && bd[p - 1] > d) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
            bd[p] = d; bi[p] = k;
        } else if (d < bd[UGLAD_KQ - 1]) {
            int p = UGLAD_KQ - 1;
            while (p > 0 && bd[p - 1] > d) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
            bd[p] = d; bi[p] = k;
        }
    }
    int64_t sum_reach = 0, sum_rec = 0;
    for (int t = 0; t < UGLAD_KQ; t++) {
        int32_t r = bd[t] > st->kd[bi[t]] ? bd[t] : st->kd[bi[t]];
        sum_reach += r;
        sum_rec += st->rec[bi[t]];
    }
    return sum_rec * sum_reach;
}

uint8_t uglad_stream_score(const uglad_stream_t *st, const int8_t *xq)
{
    int32_t sg = uglad_score_global(xq);
    int64_t sl = uglad_stream_local(st, xq);
    uint8_t ug = 0, ul = 0;
    for (int i = 0; i < UGLAD_NB - 1; i++) {
        if (st->thG[i] <= sg) ug++;
        if (st->thL[i] <= sl) ul++;
    }
    return ug > ul ? ug : ul;
}

int uglad_stream_observe_gated(uglad_stream_t *st, const int8_t *xq,
                               const int32_t *thG0, const int64_t *thL0)
{
    /* gate predicate: fused rank under the INITIAL model tables */
    int32_t sg = uglad_score_global(xq);
    int64_t sl0 = uglad_score_local(xq);
    int ug = 0, ul = 0;
    for (int i = 0; i < UGLAD_NB - 1; i++) {
        if (thG0[i] <= sg) ug++;
        if (thL0[i] <= sl0) ul++;
    }
    int a = 3;
    if (ug < UGLAD_NB - 1 && ul < UGLAD_NB - 1)
        a = uglad_stream_observe(st, xq);       /* admitted: update */
    /* every window is buffered, scored with the current stream tables */
    if (st->nbuf < UGLAD_SBUF) {
        st->bufG[st->nbuf] = sg;
        st->bufL[st->nbuf] = uglad_stream_local(st, xq);
        st->nbuf++;
    }
    return a;
}
