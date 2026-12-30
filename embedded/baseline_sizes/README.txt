Cortex-M4 flash sizing of per-baseline C scorer templates.
Each sc_*.c is a minimal integer scorer at the synthetic configuration
(d=16, K=32, NB=64 levels, H=32, BINS=16, NC=14 components); bm.h carries
dummy tables with the right shapes and types, so arm-none-eabi-size gives
the true code+tables flash of a per-method deployment:

  sc_kmeans.c  988 B   (isqrt + K distance pass + threshold scan)
  sc_ae.c     1580 B   (int8 encoder/decoder + squared error + scan)
  sc_hbos.c   1900 B   (16-bin x d edge/height tables + scan)
  sc_mahal.c   744 B   (int8 Cholesky factor, int16 scales, scan)
  sc_pca.c     708 B   (mean + int8 components + scan)

muGLAD deployed scorer object on the real headers: 3,200 B (M4) / 3,400 B (M0).
Rebuild any template with:
  arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -ffreestanding \
    -ffunction-sections -fdata-sections -c sc_kmeans.c -o /tmp/x.o
  arm-none-eabi-size /tmp/x.o
