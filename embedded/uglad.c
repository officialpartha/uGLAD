/* uglad.c - muGLAD integer-only anomaly detector.
 * No floats, no dynamic memory. Flash: model tables (see uglad_model.h).
 * RAM at runtime: O(UGLAD_KQ) scratch only.
 */
#include "uglad.h"

/* cosine LUT generated into uglad_model.h */

/* floor integer square root (exact for all uint32) */
static uint32_t isqrt32(uint32_t n)
{
    uint32_t x = n, c = 0, d = 1u << 30;
    while (d > n) d >>= 2;
    while (d) {
        if (x >= c + d) { x -= c + d; c = (c >> 1) + d; }
        else c >>= 1;
        d >>= 2;
    }
    return c;
}

int32_t uglad_score_global(const int8_t *xq)
{
    int32_t s = 0;
    for (int i = 0; i < UGLAD_DFFT; i++) {
        int32_t acc = 0;
        for (int j = 0; j < UGLAD_D; j++)
            acc += (int32_t)xq[j] * (int32_t)uglad_Wq[j * UGLAD_DFFT + i];
        /* phase in LUT units; arithmetic shift matches python floor-div */
        int32_t idx = (int32_t)(((int64_t)acc * (int64_t)uglad_mult) >> uglad_shift)
                      + (int32_t)uglad_bidx[i];
        s += (int32_t)uglad_wq[i] * (int32_t)uglad_cos_lut[idx & 255];
    }
    return s;
}

int64_t uglad_score_local(const int8_t *xq)
{
    int32_t bd[UGLAD_KQ];
    int bi[UGLAD_KQ];
    int n = 0;
    for (int k = 0; k < UGLAD_K; k++) {
        int32_t d2 = 0;
        for (int j = 0; j < UGLAD_D; j++) {
            int32_t e = (int32_t)xq[j] - (int32_t)uglad_Cq[k * UGLAD_D + j];
            d2 += e * e;
        }
        int32_t dist = (int32_t)isqrt32((uint32_t)d2);
        if (dist < 1) dist = 1;
        /* insertion into top-kq (ascending by dist) */
        if (n < UGLAD_KQ) {
            int p = n++;
            while (p > 0 && bd[p - 1] > dist) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
            bd[p] = dist; bi[p] = k;
        } else if (dist < bd[UGLAD_KQ - 1]) {
            int p = UGLAD_KQ - 1;
            while (p > 0 && bd[p - 1] > dist) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
            bd[p] = dist; bi[p] = k;
        }
    }
    int32_t sum_reach = 0, sum_rec = 0;
    for (int t = 0; t < UGLAD_KQ; t++) {
        int32_t reach = bd[t] > (int32_t)uglad_kdq[bi[t]] ? bd[t] : (int32_t)uglad_kdq[bi[t]];
        sum_reach += reach;
        sum_rec += uglad_rec[bi[t]];
    }
    /* PLOF (monotone form): sum(1/LRD) * sum(reach) */
    return (int64_t)sum_rec * (int64_t)sum_reach;
}

static uint8_t bucket_of(const int32_t *th, int32_t s)
{
    /* number of thresholds <= s  (matches np.searchsorted(th, s, 'right')) */
    uint8_t u = 0;
    for (int i = 0; i < UGLAD_NB - 1; i++)
        if (th[i] <= s) u++;
    return u;
}

uint8_t uglad_u_global(const int8_t *xq) { return bucket_of(uglad_thG, uglad_score_global(xq)); }
uint8_t uglad_u_local(const int8_t *xq)
{
    int64_t s = uglad_score_local(xq);
    uint8_t u = 0;
    for (int i = 0; i < UGLAD_NB - 1; i++)
        if (uglad_thL[i] <= s) u++;
    return u;
}

uint8_t uglad_score(const int8_t *xq)
{
    uint8_t ug = uglad_u_global(xq), ul = uglad_u_local(xq);
    return ug > ul ? ug : ul;
}

/* ------------------------------------------------------------------ */
/* Integer input scaling (replaces the float32 per-feature scales).    */
/* The host exports, per feature, a Q15 multiplier sxm and an extra    */
/* shift sxe such that  xq = sat8((xf*sxm + rnd) >> (12+sxe))          */
/* reproduces the trained round(x/sx) mapping from Q12 fixed-point     */
/* features xf. Python-side agreement is checked at export time.       */
int8_t uglad_quant_i8(int32_t xf, int j)
{
    int sh = UGLAD_QFB + (int)uglad_sxe[j];
    int32_t rnd = (int32_t)1 << (sh - 1);
    int64_t p = (int64_t)xf * (int64_t)uglad_sxm[j] + rnd;
    int64_t v = p >> sh;
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    return (int8_t)v;
}

/* ------------------------------------------------------------------ */
/* Tie-break composite ranking score. Calibration bucket in the high   */
/* bits, raw branch score of the winning branch in the low bits, so    */
/* windows tied in the top bucket are ordered by the raw int32 score   */
/* the device already computed. Monotone in (bucket, raw).             */
#define TB_RAW_BITS 20
#define TB_RAW_OFF  (1 << (TB_RAW_BITS - 1))
static int64_t tb_comp(int32_t u, int64_t raw, int shift)
{
    int64_t r = (raw >= 0 ? raw : -raw) >> shift;   /* magnitude, scaled */
    if (r > (TB_RAW_OFF - 1)) r = TB_RAW_OFF - 1;
    return ((int64_t)u << TB_RAW_BITS) + TB_RAW_OFF + (raw < 0 ? -r : r);
}
int64_t uglad_score64(const int8_t *xq)
{
    int32_t sg = uglad_score_global(xq);
    int64_t sl = uglad_score_local(xq);
    int64_t cg = tb_comp(uglad_u_global(xq), sg, 8);
    int64_t cl = tb_comp(uglad_u_local(xq), sl, 12);
    return cg > cl ? cg : cl;
}
