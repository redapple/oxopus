#include <math.h>
#include <stdio.h>
#include <opus.h>
int main(void) {
  int err, i, k, n;
  float x[160];
  static unsigned char p[4000];
  OpusEncoder *e = opus_encoder_create(8000, 1, OPUS_APPLICATION_RESTRICTED_SILK, &err);
  opus_encoder_ctl(e, OPUS_SET_BITRATE(OPUS_BITRATE_MAX));
  opus_encoder_ctl(e, OPUS_SET_VBR(0));
  opus_encoder_ctl(e, OPUS_SET_COMPLEXITY(10));
  for (k = 0; k < 100; k++) {
    for (i = 0; i < 160; i++) x[i] = .5 * sin(2 * M_PI * 997 * (k * 160 + i) / 8000);
    n = opus_encode_float(e, x, 160, p, sizeof p);
    printf("packet %d: %d bytes\n", k, n);
    fflush(stdout);
  }
  return 0;
}
