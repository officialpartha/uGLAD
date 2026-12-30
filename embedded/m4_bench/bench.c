/* Bare-metal Cortex-M4 benchmark harness for the muGLAD deployed scorer.
 *
 * Target: QEMU mps2-an386 (Cortex-M4). Build: see ../m4_bench/build.sh.
 *
 * Timing: ARM semihosting SYS_ELAPSED (op 0x30). QEMU backs it with the
 * icount virtual clock; with -icount shift=0 the virtual clock advances
 * 1 ns per executed instruction and SYS_ELAPSED reports 100 ns units, so
 * elapsed_units = executed instructions / 10. A nop-loop calibration
 * (nop, cmp, branch = 3 instructions/iteration) verifies the ratio on
 * every run. Numbers are therefore calibrated INSTRUCTION COUNTS, not
 * silicon cycles - the paper labels them as such.
 */
#include <stdint.h>
#include <stddef.h>
#include "uglad.h"
#include "uglad_testvectors.h"

/* ---- semihosting ---- */
static int sh_call(int op, void *arg)
{
    register int r0 __asm__("r0") = op;
    register void *r1 __asm__("r1") = arg;
    __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

static void sh_puts(const char *s) { sh_call(0x04 /*SYS_WRITE0*/, (void *)(uintptr_t)s); }
static void sh_exit(void)
{
    static uint32_t arg[2] = {0x20026, 0};   /* ADP_Stopped_ApplicationExit */
    sh_call(0x18 /*SYS_EXIT*/, arg);
    for (;;) { }
}

/* ---- timing ---- */
static uint64_t elapsed(void)
{
    uint32_t block[2] = {0, 0};
    sh_call(0x30 /*SYS_ELAPSED*/, block);
    return ((uint64_t)block[1] << 32) | block[0];
}

__attribute__((noinline)) static void nop_loop(int n)
{
    for (int i = 0; i < n; i++) { __asm__ volatile("nop"); }
}

/* ---- vector table + reset ---- */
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

/* ---- number printing (decimal of x) ---- */
static void put_u64_line(const char *name, uint64_t v)
{
    char buf[110], num[24];
    int i = 0;
    char *b = buf;
    const char *p = name;
    while (*p) *b++ = *p++;
    if (v == 0) num[i++] = '0';
    while (v) { num[i++] = (char)('0' + (v % 10)); v /= 10; }
    while (i) *b++ = num[--i];
    *b++ = '\n'; *b = 0;
    sh_puts(buf);
}

/* ---- benchmark ---- */
#define ROUNDS 200

static uint64_t bench(const char *name, uint8_t (*fn)(const int8_t *))
{
    volatile uint32_t sink = 0;
    uint64_t t0 = elapsed();
    for (int r = 0; r < ROUNDS; r++)
        for (int i = 0; i < UGLAD_NTV; i++)
            sink += fn(tv_x[i]);
    uint64_t dt = elapsed() - t0;
    uint64_t n = (uint64_t)ROUNDS * UGLAD_NTV;
    put_u64_line(name, dt);                       /* raw units */
    put_u64_line("per100 ", (dt * 100u) / n);     /* units per call x100 */
    (void)sink;
    return dt;
}

static uint64_t bench64(const char *name, int64_t (*fn)(const int8_t *))
{
    volatile uint64_t sink = 0;
    uint64_t t0 = elapsed();
    for (int r = 0; r < ROUNDS; r++)
        for (int i = 0; i < UGLAD_NTV; i++)
            sink += (uint64_t)fn(tv_x[i]);
    uint64_t dt = elapsed() - t0;
    uint64_t n = (uint64_t)ROUNDS * UGLAD_NTV;
    put_u64_line(name, dt);
    put_u64_line("per100 ", (dt * 100u) / n);
    (void)sink;
    return dt;
}

static int64_t g_wrap(const int8_t *x) { return (int64_t)uglad_score_global(x); }
static int64_t l_wrap(const int8_t *x) { return (int64_t)uglad_score_local(x); }

__attribute__((noinline)) void m1_start(void) { __asm__ volatile(""); }
__attribute__((noinline)) void m1_end(void)   { __asm__ volatile(""); }
__attribute__((noinline)) void m2_start(void) { __asm__ volatile(""); }
__attribute__((noinline)) void m2_end(void)   { __asm__ volatile(""); }
__attribute__((noinline)) void m3_start(void) { __asm__ volatile(""); }
__attribute__((noinline)) void m3_end(void)   { __asm__ volatile(""); }
__attribute__((noinline)) void m0_start(void) { __asm__ volatile(""); }
__attribute__((noinline)) void m0_end(void)   { __asm__ volatile(""); }

static int main_(void)
{
    sh_puts("m4-bench start\n");
    int bad = 0;
    for (int i = 0; i < UGLAD_NTV; i++)
        if (uglad_score(tv_x[i]) != tv_fused[i]) bad++;
    if (bad) { sh_puts("FAIL vectors\n"); sh_exit(); }
    sh_puts("vectors OK\n");

    /* semihosting-call overhead: 8 back-to-back elapsed pairs */
    {
        uint64_t ovh_min = UINT64_MAX;
        for (int k = 0; k < 8; k++) {
            uint64_t a = elapsed();
            uint64_t b = elapsed();
            uint64_t d = b - a;
            if (d < ovh_min) ovh_min = d;
        }
        put_u64_line("ovh ", ovh_min);
        const int N = 1000000;             /* 3 instructions per iteration */
        uint64_t t0 = elapsed();
        nop_loop(N);
        uint64_t dt = elapsed() - t0 - ovh_min;
        put_u64_line("calib-units ", dt);  /* net units for 3e6 instructions */
    }

#ifdef COUNT_MODE
    /* exact instruction counting mode: markers + tight loops, no semihosting
     * inside the measured regions */
    {
#ifndef COUNT_ROUNDS
#define COUNT_ROUNDS 5
#endif
        const int R = COUNT_ROUNDS;
        volatile uint32_t sink = 0;
        m0_start();
        nop_loop(300000);
        m0_end();
        m1_start();
        for (int r = 0; r < R; r++)
            for (int i = 0; i < UGLAD_NTV; i++) sink += (uint32_t)uglad_score_global(tv_x[i]);
        m1_end();
        m2_start();
        for (int r = 0; r < R; r++)
            for (int i = 0; i < UGLAD_NTV; i++) sink += (uint64_t)uglad_score_local(tv_x[i]);
        m2_end();
        m3_start();
        for (int r = 0; r < R; r++)
            for (int i = 0; i < UGLAD_NTV; i++) sink += uglad_score(tv_x[i]);
        m3_end();
        sh_puts("regions done\n");
        (void)sink;
    }
#else
    for (int r = 0; r < 3; r++) {
        bench64("global", g_wrap);
        bench64("local", l_wrap);
        bench("fused", uglad_score);
    }
#endif
    sh_puts("m4-bench end\n");
    return 0;
}
