/* Per-function checks of the SILK encoder port against plain-C libopus.
 *   silk_unit NAME [ARGS...] < input > output
 * Rust counterpart: `oxopus::silk_enc::unit::run`, driven by tools/silk_unit.sh,
 * which compares the outputs byte for byte. Input/output formats per NAME:
 *   resample OUT_HZ   int16 48 kHz mono in (fed in 10 ms blocks) -> int16 out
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
  fprintf(stderr, "unknown function\n"); return 2;
}
