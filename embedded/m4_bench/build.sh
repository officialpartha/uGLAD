#!/bin/sh
# Cortex-M4/M0 measurements for the paper (QEMU emulation).
# 1. exact instruction counts by ROUND DIFFERENCE: build bench_stream.c twice
#    for the same region (-DREG_M1..M4 -DREG_BENCH_NOGATE) with -DCOUNT_ROUNDS=1
#    and =0, run each under
#    qemu-system-arm -M mps2-an386 (or microbit, -T link_m0.ld) -nographic
#      -serial none -monitor none -semihosting-config enable=on,target=native
#      -accel tcg,one-insn-per-tb=on -icount shift=0,align=off,sleep=off
#      -d exec -D trace.log -kernel <elf>
#    and subtract the two trace line counts: the difference is exactly
#    COUNT_ROUNDS x 118 windows of the region. (Marker-function slicing is
#    unreliable: identical empty marker functions are folded at -O2, and long
#    traces hit filesystem limits.) Per-window counts in Table instr are
#    delta/118.
# 2. deployable footprint (scorer + model tables, no harness):
set -e
cd "$(dirname "$0")/.."
arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -ffreestanding -Icwru -c uglad.c -o uglad_m4.o
arm-none-eabi-size uglad_m4.o
