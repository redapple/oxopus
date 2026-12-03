/* Reference encoder harness: libopus (plain C float build), CELT-only
 * (RESTRICTED_LOWDELAY), fixed configuration so that the packets are a pure
 * function of the input PCM.
 *
 *   enc_ref in.f32 out.pkts channels bitrate complexity frame_ms [vbr|cvbr] [max=BYTES] [lsb=BITS]
 *
 * in.f32: 48 kHz interleaved f32le with `channels` channels.
 * out.pkts: u32le length + packet, like the decoder fixtures.
 * Default is CBR; pass "vbr" (or "cvbr") as 7th argument for VBR modes.
 * bitrate may be "auto" (OPUS_AUTO) or "max" (OPUS_BITRATE_MAX). max= is the
 * output buffer size passed as max_data_bytes (default 4000), lsb= the input
 * bit depth (OPUS_SET_LSB_DEPTH, default 24).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <opus.h>

int main(int argc, char **argv) {
  if (argc < 7) { fprintf(stderr, "usage: %s in.f32 out.pkts channels bitrate complexity frame_ms [vbr|cvbr]\n", argv[0]); return 2; }
  int ch = atoi(argv[3]), cx = atoi(argv[5]);
  int bitrate = !strcmp(argv[4], "auto") ? OPUS_AUTO : !strcmp(argv[4], "max") ? OPUS_BITRATE_MAX : atoi(argv[4]);
  int maxb = 4000, lsb = 24;
  double ms = atof(argv[6]);
  int vbr = 0, cvbr = 0;
  for (int i = 7; i < argc; i++) {
    if (!strncmp(argv[i], "max=", 4)) maxb = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "lsb=", 4)) lsb = atoi(argv[i] + 4);
    else { vbr = 1; cvbr = !strcmp(argv[i], "cvbr"); }
  }
  int fs = (int)(48000 * ms / 1000.0 + 0.5);
  FILE *f = fopen(argv[1], "rb"); if (!f) { perror("in"); return 1; }
  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  long n = sz / (4 * ch);
  float *pcm = malloc((size_t)n * ch * 4);
  if (fread(pcm, 4, (size_t)n * ch, f) != (size_t)n * ch) { fprintf(stderr, "short read\n"); return 1; }
  fclose(f);
  int err;
  OpusEncoder *e = opus_encoder_create(48000, ch, OPUS_APPLICATION_RESTRICTED_LOWDELAY, &err);
  if (err) { fprintf(stderr, "create: %d\n", err); return 1; }
  opus_encoder_ctl(e, OPUS_SET_BITRATE(bitrate));
  opus_encoder_ctl(e, OPUS_SET_COMPLEXITY(cx));
  opus_encoder_ctl(e, OPUS_SET_VBR(vbr));
  opus_encoder_ctl(e, OPUS_SET_VBR_CONSTRAINT(cvbr));
  opus_encoder_ctl(e, OPUS_SET_BANDWIDTH(OPUS_BANDWIDTH_FULLBAND));
  opus_encoder_ctl(e, OPUS_SET_MAX_BANDWIDTH(OPUS_BANDWIDTH_FULLBAND));
  opus_encoder_ctl(e, OPUS_SET_SIGNAL(OPUS_AUTO));
  opus_encoder_ctl(e, OPUS_SET_INBAND_FEC(0));
  opus_encoder_ctl(e, OPUS_SET_DTX(0));
  opus_encoder_ctl(e, OPUS_SET_LSB_DEPTH(lsb));
  opus_encoder_ctl(e, OPUS_SET_PACKET_LOSS_PERC(0));
  if (ch == 2) opus_encoder_ctl(e, OPUS_SET_FORCE_CHANNELS(2));
  FILE *o = fopen(argv[2], "wb");
  unsigned char *buf = malloc(maxb > 0 ? maxb : 1);
  long frames = 0;
  for (long p = 0; p + fs <= n; p += fs) {
    int r = opus_encode_float(e, pcm + (size_t)p * ch, fs, buf, maxb);
    if (r < 0) { fprintf(stderr, "encode: %d\n", r); return 1; }
    uint32_t len = (uint32_t)r;
    fwrite(&len, 4, 1, o); fwrite(buf, 1, r, o);
    frames++;
  }
  fclose(o);
  fprintf(stderr, "%ld frames\n", frames);
  return 0;
}
