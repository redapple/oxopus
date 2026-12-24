/* Kernel timings of libopus's own fixed-point SILK analysis (docs/FIXED_SILK_PLAN.md, F2
 * stop/go): silk_warped_autocorrelation_FIX and silk_burg_modified, plain C and the SIMD
 * versions the stock build dispatches to (NEON warped autocorrelation on aarch64, SSE4.1 Burg
 * on x86-64). Same synthetic signal and sizes as `silkunit fix_bench` (16 kHz, window 240,
 * shaping order 24, Burg 4 x (80 + 16) order 16), so the two outputs compare line by line.
 *   silk_fix_bench [REPS]   (x86-64: link against references/build-opus-fix-stock/libopus.a; arm64: see
 *                            .github/workflows/silk-fix-bench.yml)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "opus_types.h"

void silk_warped_autocorrelation_FIX_c(opus_int32 *corr, int *scale, const opus_int16 *input, const int warping_Q16,
                                       const int length, const int order);
void silk_burg_modified_c(opus_int32 *res_nrg, int *res_nrg_Q, opus_int32 A_Q16[], const opus_int16 x[],
                          const opus_int32 minInvGain_Q30, const int subfr_length, const int nb_subfr, const int D, int arch);
int silk_pitch_analysis_core(const opus_int16 *frame_unscaled, int *pitch_out, opus_int16 *lagIndex, opus_int8 *contourIndex,
                             int *LTPCorr_Q15, int prevLag, const opus_int32 search_thres1_Q16, const int search_thres2_Q13,
                             const int Fs_kHz, const int complexity, const int nb_subfr, int arch);
#if defined(__aarch64__)
void silk_warped_autocorrelation_FIX_neon(opus_int32 *corr, int *scale, const opus_int16 *input, const int warping_Q16,
                                          const int length, const int order);
#endif
#if defined(__x86_64__)
void silk_burg_modified_sse4_1(opus_int32 *res_nrg, int *res_nrg_Q, opus_int32 A_Q16[], const opus_int16 x[],
                               const opus_int32 minInvGain_Q30, const int subfr_length, const int nb_subfr, const int D, int arch);
#endif

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static volatile opus_int32 sink;

int main(int argc, char **argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 20000;
  int n = 16000 * 4, win = 240, order = 24, warp = 15729, blocks = n / win - 1;
  opus_int16 *x = malloc(n * sizeof(*x));
  unsigned seed = 1;
  for (int i = 0; i < n; i++) { /* the generator of silkunit fix_bench */
    seed = seed * 1664525u + 1013904223u;
    double noise = ((int)(seed >> 16) - 32768) / 32768.0, t = i / 16000.0;
    double env = 0.5 + 0.5 * sin(2 * M_PI * 3.0 * t);
    x[i] = (opus_int16)(env * (6000.0 * sin(2 * M_PI * (120.0 + 40.0 * t) * t) + 1500.0 * noise));
  }
  opus_int32 corr[25], a[24], nrg; int scale, q; double t0;
#define TIME(name, call) \
  call; t0 = now(); for (int r = 0; r < reps; r++) { int b = r % blocks; call; sink += corr[0] + a[0]; } \
  printf("%-28s %9.1f ns/call\n", name, (now() - t0) * 1e9 / reps);
  int b = 0;
  TIME("wac libopus C", silk_warped_autocorrelation_FIX_c(corr, &scale, x + b * win, warp, win, order))
#if defined(__aarch64__)
  TIME("wac libopus NEON", silk_warped_autocorrelation_FIX_neon(corr, &scale, x + b * win, warp, win, order))
#endif
  TIME("burg libopus C", silk_burg_modified_c(&nrg, &q, a, x + b * win, 107374, 96, 4, 16, 0))
#if defined(__x86_64__)
  if (__builtin_cpu_supports("sse4.1")) {
    TIME("burg libopus SSE4.1", silk_burg_modified_sse4_1(&nrg, &q, a, x + b * win, 107374, 96, 4, 16, 0))
  }
#endif
  { /* pitch core: 16 kHz, 20 ms (640-sample buffer), complexity 2, plain C kernels (arch 0) */
    int pitch[4], lc; opus_int16 li; opus_int8 ci; int pb = n / 640 - 1;
    TIME("pitch libopus C", (lc = 16384, silk_pitch_analysis_core(x + (b % pb) * 640, pitch, &li, &ci, &lc, 100, 52429, 2458, 16, 2, 4, 0)))
  }
  (void)b;
  return 0;
}
