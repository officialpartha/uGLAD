/* test_main.c - verifies the embedded muGLAD against Python-generated vectors:
 * bucket scores, the integer input scaling, and the tie-break composite. */
#include <stdio.h>
#include "uglad.h"
#include "uglad_testvectors.h"

int main(void)
{
    int fail = 0, q_fail = 0, tb_fail = 0;
    for (int i = 0; i < UGLAD_NTV; i++) {
        uint8_t ug = uglad_u_global(tv_x[i]);
        uint8_t ul = uglad_u_local(tv_x[i]);
        uint8_t f = uglad_score(tv_x[i]);
        if (ug != tv_uG[i] || ul != tv_uL[i] || f != tv_fused[i]) {
            fail++;
            printf("MISMATCH tv %d: uG %d vs %d, uL %d vs %d, fused %d vs %d\n",
                   i, ug, tv_uG[i], ul, tv_uL[i], f, tv_fused[i]);
        }
        /* device-side quantization from Q12 fixed features */
        int8_t xq[UGLAD_D];
        for (int j = 0; j < UGLAD_D; j++)
            xq[j] = uglad_quant_i8((int32_t)tv_xf[i][j], j);
        for (int j = 0; j < UGLAD_D; j++)
            if (xq[j] != tv_x[i][j]) { q_fail++; break; }
        /* tie-break composite */
        int64_t f64 = uglad_score64(tv_x[i]);
        if (f64 != tv_fused64[i]) tb_fail++;
    }
    printf("vectors: %d, bucket-score failures: %d, quant failures: %d, tie-break failures: %d\n",
           UGLAD_NTV, fail, q_fail, tb_fail);

    long reps = 200000;
    volatile uint8_t sink = 0;
    for (long r = 0; r < reps; r++) sink = uglad_score(tv_x[r % UGLAD_NTV]);
    (void)sink;
    return fail + q_fail + tb_fail > 0;
}
