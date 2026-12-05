/* app_bench in.f32 ch bitrate cx audio|rld cbr|vbr|cvbr reps [out.pkts]
 * Encode-only time of opus_encode_float, 20 ms frames, best of reps. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <opus.h>

int main(int argc, char **argv) {
  if (argc < 8) return 2;
  int ch = atoi(argv[2]), bitrate = atoi(argv[3]), cx = atoi(argv[4]);
  int app = !strcmp(argv[5], "audio") ? OPUS_APPLICATION_AUDIO : OPUS_APPLICATION_RESTRICTED_LOWDELAY;
  int vbr = strcmp(argv[6], "cbr") != 0, cvbr = !strcmp(argv[6], "cvbr");
  int reps = atoi(argv[7]);
  FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  long n = sz / (4 * ch);
  float *pcm = malloc((size_t)n * ch * 4);
  if (fread(pcm, 4, (size_t)n * ch, f) != (size_t)n * ch) return 1;
  fclose(f);
  unsigned char buf[4000];
  double best = 1e9; long bytes = 0;
  for (int r = 0; r < reps; r++) {
    int err;
    OpusEncoder *e = opus_encoder_create(48000, ch, app, &err);
    opus_encoder_ctl(e, OPUS_SET_BITRATE(bitrate));
    opus_encoder_ctl(e, OPUS_SET_COMPLEXITY(cx));
    opus_encoder_ctl(e, OPUS_SET_VBR(vbr));
    opus_encoder_ctl(e, OPUS_SET_VBR_CONSTRAINT(cvbr));
    FILE *o = (r == 0 && argc > 8) ? fopen(argv[8], "wb") : NULL;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    bytes = 0;
    for (long p = 0; p + 960 <= n; p += 960) {
      int len = opus_encode_float(e, pcm + (size_t)p * ch, 960, buf, sizeof buf);
      if (len < 0) return 1;
      bytes += len;
      if (o) { unsigned l = len; fwrite(&l, 4, 1, o); fwrite(buf, 1, len, o); }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (o) fclose(o);
    double s = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    if (s < best) best = s;
    opus_encoder_destroy(e);
  }
  printf("%.1f ms %.0fx %ld B\n", best * 1e3, (n / 48000.0) / best, bytes);
  return 0;
}
