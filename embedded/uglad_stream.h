/* uglad_stream.h - on-device absorb/spawn/merge prototype update with
 * recalibration, all-integer. Fixed point: centroids Q8 (int8 domain x256),
 * radii and distances Q8, local scores Q15*Q8, thresholds int32/int64.
 * The update writes back into the same tables the deployed scorer reads,
 * so no second scorer is needed after an update.
 */
#ifndef UGLAD_STREAM_H
#define UGLAD_STREAM_H

#include <stdint.h>
#include "uglad.h"

#define UGLAD_SMAX   48      /* prototype cap (spawn until full, then merge) */
#define UGLAD_SBUF   256     /* buffered scores for recalibration            */
#define UGLAD_BETA   2       /* absorb if dist <= 2 x radius                 */
#define UGLAD_RMIN   474     /* spawn radius, Q8 (~0.05 std / sx)            */

typedef struct {
    int16_t cent[UGLAD_SMAX][UGLAD_D];  /* Q8 centroids                              */
    int32_t rad[UGLAD_SMAX];            /* Q8 radii                                  */
    int32_t cnt[UGLAD_SMAX];
    int32_t kd[UGLAD_SMAX];             /* Q8 k-distances (refresh)                  */
    int32_t rec[UGLAD_SMAX];            /* Q15 1/LRD               (refresh)         */
    int K;
    /* recalibration buffers (branch scores of streamed windows) */
    int32_t bufG[UGLAD_SBUF];
    int64_t bufL[UGLAD_SBUF];
    int nbuf;
    int32_t thG[UGLAD_NB - 1];
    int64_t thL[UGLAD_NB - 1];
} uglad_stream_t;

void uglad_stream_init(uglad_stream_t *st);
/* feed one window in int8 model domain; returns 0=absorb 1=spawn 2=merge */
int uglad_stream_observe(uglad_stream_t *st, const int8_t *xq);
/* rebuild the calibration thresholds from the buffered scores */
void uglad_stream_recalibrate(uglad_stream_t *st);
/* post-update local score (Q8 domain) and calibrated fused rank 0..64 */
int64_t uglad_stream_local(const uglad_stream_t *st, const int8_t *xq);
uint8_t uglad_stream_score(const uglad_stream_t *st, const int8_t *xq);

#endif

/* gated observe: windows whose fused rank under the INITIAL calibration
 * tables (thG0/thL0, from the model header) lands in the top bucket are
 * treated as possible faults: they are buffered for recalibration but never
 * absorbed, spawned or merged. Returns 3 = rejected, else observe()'s code.
 * Under a pure operating-point shift this rejects the whole stream and the
 * update degrades gracefully to recalibration only. */
int uglad_stream_observe_gated(uglad_stream_t *st, const int8_t *xq,
                               const int32_t *thG0, const int64_t *thL0);
