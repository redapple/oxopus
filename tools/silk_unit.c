/* Per-function checks of the SILK encoder port against plain-C libopus.
 *   silk_unit NAME [ARGS...] < input > output
 * Rust counterpart: `oxopus::silk_enc::unit::run`, driven by tools/silk_unit.sh,
 * which compares the outputs byte for byte. Input/output formats per NAME:
 *   resample OUT_HZ   int16 48 kHz mono in (fed in 10 ms blocks) -> int16 out
 *   vad FS_KHZ MS     int16 frames in -> per frame int32 SA_Q8, tilt_Q15, quality_Q15[4]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "main.h"
#include "resampler_structs.h"

static unsigned char *read_all(size_t *n) {
  size_t cap = 1 << 20, len = 0; unsigned char *b = malloc(cap); size_t r;
  while ((r = fread(b + len, 1, cap - len, stdin)) > 0) { len += r; if (len == cap) b = realloc(b, cap *= 2); }
  *n = len; return b;
}

int main(int argc, char **argv) {
  size_t n; unsigned char *in = read_all(&n);
  if (argc >= 3 && !strcmp(argv[1], "resample")) {
    int out_hz = atoi(argv[2]);
    silk_resampler_state_struct S;
    silk_resampler_init(&S, 48000, out_hz, 1);
    const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 2, blk = 480;
    opus_int16 out[480];
    for (size_t p = 0; p + blk <= ns; p += blk) {
      silk_resampler(&S, out, x + p, blk);
      fwrite(out, 2, blk * out_hz / 48000, stdout);
    }
    return 0;
  }
  if (argc >= 4 && !strcmp(argv[1], "vad")) {
    int fs = atoi(argv[2]), ms = atoi(argv[3]);
    silk_encoder_state *st = calloc(1, sizeof(*st));
    st->fs_kHz = fs; st->frame_length = fs * ms;
    silk_VAD_Init(&st->sVAD);
    const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 2;
    for (size_t p = 0; p + st->frame_length <= ns; p += st->frame_length) {
      silk_VAD_GetSA_Q8_c(st, x + p);
      opus_int32 o[6] = { st->speech_activity_Q8, st->input_tilt_Q15, st->input_quality_bands_Q15[0],
        st->input_quality_bands_Q15[1], st->input_quality_bands_Q15[2], st->input_quality_bands_Q15[3] };
      fwrite(o, 4, 6, stdout);
    }
    return 0;
  }
  fprintf(stderr, "unknown function\n"); return 2;
}
