/* stream_test.c - validates the integer stream update (plain and gated)
 * against the Python integer specification (python/uglad_stream_int.py) on
 * the CWRU load-change sequence: per-window actions, final prototype count,
 * recalibrated thresholds, and per-window fused scores. */
#include <stdio.h>
#include "uglad_stream.h"
#include "uglad_stream_tv.h"
#include "uglad_stream_tv_gated.h"

uglad_stream_t st;

int main(void)
{
    int fail = 0;
    /* ---- plain sequence (clean fold) ---- */
    uglad_stream_init(&st);
    for (int i = 0; i < STV_NAD; i++) {
        int a = uglad_stream_observe(&st, stv_ad[i]);
        if (a != stv_act[i]) {
            fail++;
            printf("ACTION MISMATCH %d: %d vs %d\n", i, a, stv_act[i]);
        }
        if (st.nbuf < UGLAD_SBUF) {
            st.bufG[st.nbuf] = uglad_score_global(stv_ad[i]);
            st.bufL[st.nbuf] = uglad_stream_local(&st, stv_ad[i]);
            st.nbuf++;
        }
    }
    if (st.K != STV_K_FINAL) { fail++; printf("K MISMATCH %d vs %d\n", st.K, STV_K_FINAL); }
    uglad_stream_recalibrate(&st);
    for (int t = 0; t < 63; t++) {
        if (st.thG[t] != stv_thG[t]) { fail++; printf("thG %d\n", t); }
        if (st.thL[t] != stv_thL[t]) { fail++; printf("thL %d\n", t); }
    }
    int sfail = 0;
    for (int i = 0; i < STV_NEV; i++) {
        uint8_t u = uglad_stream_score(&st, stv_ev[i]);
        if (u != stv_fu[i]) sfail++;
    }
    printf("plain : %d windows, action fails: %d, threshold fails: %d, score fails: %d/%d\n",
           STV_NAD, fail, fail, sfail, STV_NEV);
    int fail0 = fail;

    /* ---- gated sequence A: 10% faults, whole stream rejected (shift) ---- */
    uglad_stream_init(&st);
    int ga_fail = 0;
    for (int i = 0; i < STVG_NAD; i++) {
        int a = uglad_stream_observe_gated(&st, stvg_ad[i], stvg_thG0, stvg_thL0);
        if (!stvg_admit[i] && a != 3) ga_fail++;
        if (stvg_admit[i] && a == 3) ga_fail++;
    }
    if (st.K != STVG_K_FINAL) { ga_fail++; printf("gatedA K %d vs %d\n", st.K, STVG_K_FINAL); }
    uglad_stream_recalibrate(&st);
    for (int t = 0; t < 63; t++) {
        if (st.thG[t] != stvg_thG[t]) { ga_fail++; printf("gatedA thG %d\n", t); }
        if (st.thL[t] != stvg_thL[t]) { ga_fail++; printf("gatedA thL %d\n", t); }
    }
    printf("gatedA: %d windows, gate/threshold fails: %d (K=%d)\n", STVG_NAD, ga_fail, st.K);

    /* ---- gated sequence B: train-load windows, mixed admits ---- */
    uglad_stream_init(&st);
    int gb_fail = 0;
    for (int i = 0; i < STVB_NAD; i++) {
        int a = uglad_stream_observe_gated(&st, stvb_ad[i], stvg_thG0, stvg_thL0);
        if (stvb_admit[i] && a == 3) gb_fail++;
        if (!stvb_admit[i] && a != 3) gb_fail++;
    }
    if (st.K != STVB_K_FINAL) { gb_fail++; printf("gatedB K %d vs %d\n", st.K, STVB_K_FINAL); }
    uglad_stream_recalibrate(&st);
    for (int t = 0; t < 63; t++) {
        if (st.thG[t] != stvb_thG[t]) { gb_fail++; printf("gatedB thG %d\n", t); }
        if (st.thL[t] != stvb_thL[t]) { gb_fail++; printf("gatedB thL %d\n", t); }
    }
    printf("gatedB: %d windows, gate/threshold fails: %d (K=%d)\n", STVB_NAD, gb_fail, st.K);

    return (fail > 0 || sfail > 0 || ga_fail > 0 || gb_fail > 0);
}
