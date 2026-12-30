/* Bare-metal benchmark harness for the muGLAD deployed scorer plus the
 * integer stream update. Runs on QEMU mps2-an386 (Cortex-M4, -mcpu=cortex-m4)
 * and QEMU microbit (Cortex-M0, -mcpu=cortex-m0). Measured regions are
 * bracketed by marker functions; exact instruction counts come from the QEMU
 * execution trace between marker addresses (see build.sh COUNT_MODE).
 *
 * Regions:
 *   m1: input quantization (uglad_quant_i8) on the adaptation windows
 *   m2: fused scoring (uglad_score) on the adaptation windows
 *   m3: full stream adaptation: observe + score buffering per window,
 *       recalibrate, one calibrated fused score
 *   m0: calibration loop (300,000 iterations, 3 instructions each)
 *
 * Uses the CWRU load-change vectors (uglad_stream_tv.h): the model tables
 * must be the CWRU fold (compile with -I../cwru).
 */
#include <stdint.h>
#include <stddef.h>
#include "uglad.h"
#include "uglad_stream.h"
#include "uglad_stream_tv.h"
#include "uglad_stream_tv_gated.h"

static int sh_call(int op, void *arg)
{
    register int r0 __asm__("r0") = op;
    register void *r1 __asm__("r1") = arg;
    __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

static void sh_puts(const char *s) { sh_call(0x04, (void *)(uintptr_t)s); }
static void sh_exit(void)
{
    static uint32_t arg[2] = {0x20026, 0};
    sh_call(0x18, arg);
    for (;;) { }
}

extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;

void Reset_Handler(void);
static int main_(void);

__attribute__((section(".isr_vector"), used))
static void (*const vectors[])(void) = {
    (void (*)(void))(&_estack),
    Reset_Handler,
};

void Reset_Handler(void)
{
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;
    dst = &_sbss;
    while (dst < &_ebss) *dst++ = 0;
    main_();
    sh_exit();
}

static void put_line(const char *s) { sh_puts((char *)(uintptr_t)s); }

__attribute__((noinline)) static void nop_loop(int n)
{
    for (int i = 0; i < n; i++) { __asm__ volatile("nop"); }
}

__attribute__((noinline)) void m1_start(void) { __asm__ volatile(""); }
__attribute__((noinline)) void m1_end(void)   { __asm__ volatile(""); }
__attribute__((noinline)) void m2_start(void) { __asm__ volatile(""); }
__attribute__((noinline)) void m2_end(void)   { __asm__ volatile(""); }
__attribute__((noinline)) void m3_start(void) { __asm__ volatile(""); }
__attribute__((noinline)) void m3_end(void)   { __asm__ volatile(""); }
__attribute__((noinline)) void m0_start(void) { __asm__ volatile(""); }
__attribute__((noinline)) void m0_end(void)   { __asm__ volatile(""); }
__attribute__((noinline)) void m4_start(void) { __asm__ volatile(""); }
__attribute__((noinline)) void m4_end(void)   { __asm__ volatile(""); }

static uglad_stream_t st;

static int main_(void)
{
    put_line("stream-bench start\n");
#ifndef REG_BENCH_NOGATE
    /* correctness gate: the whole sequence must match the host reference */
    uglad_stream_init(&st);
    for (int i = 0; i < STV_NAD; i++) {
        if (uglad_stream_observe(&st, stv_ad[i]) != stv_act[i]) {
            put_line("FAIL actions\n"); sh_exit();
        }
        if (st.nbuf < UGLAD_SBUF) {
            st.bufG[st.nbuf] = uglad_score_global(stv_ad[i]);
            st.bufL[st.nbuf] = uglad_stream_local(&st, stv_ad[i]);
            st.nbuf++;
        }
    }
    uglad_stream_recalibrate(&st);
    for (int i = 0; i < STV_NEV; i++)
        if (uglad_stream_score(&st, stv_ev[i]) != stv_fu[i]) {
            put_line("FAIL scores\n"); sh_exit();
        }
    put_line("vectors OK\n");
#endif

    /* gated correctness gate: both shipped gated sequences must match */
    {
        uglad_stream_init(&st);
        for (int i = 0; i < STVG_NAD; i++)
            if ((uglad_stream_observe_gated(&st, stvg_ad[i], stvg_thG0, stvg_thL0) == 3)
                != (stvg_admit[i] == 0)) {
                put_line("FAIL gatedA admit\n"); sh_exit();
            }
        if (st.K != STVG_K_FINAL) { put_line("FAIL gatedA K\n"); sh_exit(); }
        uglad_stream_recalibrate(&st);
        for (int i = 0; i < 63; i++)
            if (st.thG[i] != stvg_thG[i] || st.thL[i] != stvg_thL[i]) {
                put_line("FAIL gatedA tables\n"); sh_exit();
            }
        uglad_stream_init(&st);
        for (int i = 0; i < STVB_NAD; i++)
            if ((uglad_stream_observe_gated(&st, stvb_ad[i], stvg_thG0, stvg_thL0) == 3)
                != (stvb_admit[i] == 0)) {
                put_line("FAIL gatedB admit\n"); sh_exit();
            }
        if (st.K != STVB_K_FINAL) { put_line("FAIL gatedB K\n"); sh_exit(); }
        uglad_stream_recalibrate(&st);
        for (int i = 0; i < 63; i++)
            if (st.thG[i] != stvb_thG[i] || st.thL[i] != stvb_thL[i]) {
                put_line("FAIL gatedB tables\n"); sh_exit();
            }
        put_line("gated vectors OK\n");
    }

#ifndef COUNT_ROUNDS
#define COUNT_ROUNDS 5
#endif
    const int R = COUNT_ROUNDS;
    volatile uint32_t sink = 0;
    volatile int32_t sink2 = 0;

#if defined(REG_M0)
    m0_start();
    nop_loop(300000);
    m0_end();
#endif
#if defined(REG_M1)
    m1_start();
    for (int r = 0; r < R; r++)
        for (int i = 0; i < STV_NAD; i++)
            for (int j = 0; j < UGLAD_D; j++)
                sink2 += (int32_t)uglad_quant_i8((int32_t)stv_ad[i][j], j);
    m1_end();
#endif
#if defined(REG_M2)
    m2_start();
    for (int r = 0; r < R; r++)
        for (int i = 0; i < STV_NAD; i++)
            sink += uglad_score(stv_ad[i]);
    m2_end();
#endif
#if defined(REG_M3)
    m3_start();
    for (int r = 0; r < R; r++) {
        uglad_stream_init(&st);
        for (int i = 0; i < STV_NAD; i++) {
            uglad_stream_observe(&st, stv_ad[i]);
            if (st.nbuf < UGLAD_SBUF) {
                st.bufG[st.nbuf] = uglad_score_global(stv_ad[i]);
                st.bufL[st.nbuf] = uglad_stream_local(&st, stv_ad[i]);
                st.nbuf++;
            }
        }
        uglad_stream_recalibrate(&st);
        sink += uglad_stream_score(&st, stv_ev[0]);
    }
    m3_end();
#endif
#if defined(REG_M4)
    /* gated stream pass: the shipped alarm-gated update on the same sequence */
    m4_start();
    for (int r = 0; r < R; r++) {
        uglad_stream_init(&st);
        for (int i = 0; i < STV_NAD; i++)
            sink += uglad_stream_observe_gated(&st, stv_ad[i], stvg_thG0, stvg_thL0);
        uglad_stream_recalibrate(&st);
        sink += uglad_stream_score(&st, stv_ev[0]);
    }
    m4_end();
#endif

    put_line("regions done\n");
    (void)sink; (void)sink2;
    put_line("stream-bench end\n");
    return 0;
}
