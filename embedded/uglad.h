/* uglad.h - muGLAD integer-only anomaly detector (reference embedded implementation)
 *
 * Branch A: int8 RFF linear one-class SVM (cosine LUT, int32 accumulate)
 * Branch B: Proto-LOF on K prototypes (int16 k-dist & 1/LRD tables, Q15)
 * Fusion:   max of calibration-bucket ranks (Tippett combination)
 *
 * Input: int8 feature vector (standardized + per-feature scaled on the host
 *        during training; on-device the same affine transform is applied in
 *        fixed point before calling these functions).
 */
#ifndef UGLAD_H
#define UGLAD_H

#include <stdint.h>
#include "uglad_model.h"

/* raw integer branch scores (higher = more anomalous) */
int32_t uglad_score_global(const int8_t *xq);
int64_t uglad_score_local(const int8_t *xq);

/* calibrated bucket scores in 1..UGLAD_NB and fused Tippett max */
uint8_t uglad_u_global(const int8_t *xq);
uint8_t uglad_u_local(const int8_t *xq);
uint8_t uglad_score(const int8_t *xq);

/* integer input scaling: Q10 fixed-point feature -> int8 model domain */
#ifndef UGLAD_QFB
#define UGLAD_QFB 10
#endif
int8_t uglad_quant_i8(int32_t xf, int j);

/* tie-break composite ranking score (bucket in high bits, raw score in low bits) */
int64_t uglad_score64(const int8_t *xq);

#endif
