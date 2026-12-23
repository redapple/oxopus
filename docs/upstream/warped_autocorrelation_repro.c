#include <stdio.h>
#include <opus.h>
int main(void) {
  int err, i, k, n;
  opus_int16 x[320];
  static unsigned char p[4000];
  OpusEncoder *e = opus_encoder_create(16000, 1, OPUS_APPLICATION_RESTRICTED_SILK, &err);
  opus_encoder_ctl(e, OPUS_SET_BITRATE(24000));
  opus_encoder_ctl(e, OPUS_SET_COMPLEXITY(10));
  for (k = 0; k < 100; k++) {
    for (i = 0; i < 320; i++) x[i] = (k * 320 + i) / 160 % 2 ? -32768 : 32767; /* 50 Hz square */
    n = opus_encode(e, x, 320, p, sizeof p);
    printf("packet %d: %d bytes\n", k, n);
    fflush(stdout);
  }
  return 0;
}
