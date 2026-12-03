#include <string.h>
/* Encode-only throughput of libopus (plain C build): same configuration as
 * enc_ref (CELT-only RESTRICTED_LOWDELAY, CBR).
 *   enc_bench in.f32 channels bitrate complexity frame_ms [reps]
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <opus.h>

int main(int argc, char **argv) {
  if (argc < 6) return 2;
  int ch = atoi(argv[2]), bitrate = atoi(argv[3]), cx = atoi(argv[4]);
  double ms = atof(argv[5]);
  int reps = argc > 6 ? atoi(argv[6]) : 20;
  int fs = (int)(48000 * ms / 1000.0 + 0.5);
  FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  long n = sz / (4 * ch);
  float *pcm = malloc((size_t)n * ch * 4);
  if (fread(pcm, 4, (size_t)n * ch, f) != (size_t)n * ch) return 1;
  fclose(f);
  unsigned char buf[4000];
  double best = 1e9;
  for (int r = 0; r < reps; r++) {
    int err;
    OpusEncoder *e = opus_encoder_create(48000, ch, OPUS_APPLICATION_RESTRICTED_LOWDELAY, &err);
    opus_encoder_ctl(e, OPUS_SET_BITRATE(bitrate));
    opus_encoder_ctl(e, OPUS_SET_COMPLEXITY(cx));
    opus_encoder_ctl(e, OPUS_SET_VBR(argc > 7));
    opus_encoder_ctl(e, OPUS_SET_VBR_CONSTRAINT(argc > 7 && !strcmp(argv[7], "cvbr")));
    opus_encoder_ctl(e, OPUS_SET_BANDWIDTH(OPUS_BANDWIDTH_FULLBAND));
    opus_encoder_ctl(e, OPUS_SET_MAX_BANDWIDTH(OPUS_BANDWIDTH_FULLBAND));
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    long frames = 0;
    for (long p = 0; p + fs <= n; p += fs, frames++)
      if (opus_encode_float(e, pcm + (size_t)p * ch, fs, buf, sizeof buf) < 0) return 1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double s = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    if (s < best) best = s;
    opus_encoder_destroy(e);
    if (r == reps - 1) printf("%ld frames, best %.2f ms, %.0fx realtime\n", frames, best * 1e3, frames * ms / 1000.0 / best);
  }
  return 0;
}
