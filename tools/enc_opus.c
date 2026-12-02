/* Encodes raw s16le 48 kHz PCM to length-prefixed Opus packets with a chosen
   mode and bandwidth (OPUS_SET_FORCE_MODE is a libopus-internal CTL).
   Usage: enc_opus in.s16 out.pkts channels bitrate frame_ms mode bw [fec_pct] [dtx] [app]
     mode: silk|hybrid|celt|auto   bw: nb|mb|wb|swb|fb|auto   app: voip|audio */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <opus.h>
#define OPUS_SET_FORCE_MODE_REQUEST 11002
int main(int argc, char **argv) {
  if (argc < 8) { fprintf(stderr, "usage\n"); return 2; }
  int ch = atoi(argv[3]), br = atoi(argv[4]); double ms = atof(argv[5]);
  const char *mode = argv[6], *bws = argv[7];
  int loss = argc > 8 ? atoi(argv[8]) : 0, dtx = argc > 9 ? atoi(argv[9]) : 0;
  int app = (argc > 10 && !strcmp(argv[10], "audio")) ? OPUS_APPLICATION_AUDIO : OPUS_APPLICATION_VOIP;
  int err; OpusEncoder *e = opus_encoder_create(48000, ch, app, &err);
  opus_encoder_ctl(e, OPUS_SET_BITRATE(br));
  if (!strcmp(mode, "silk")) opus_encoder_ctl(e, OPUS_SET_FORCE_MODE_REQUEST, 1000);
  if (!strcmp(mode, "hybrid")) opus_encoder_ctl(e, OPUS_SET_FORCE_MODE_REQUEST, 1001);
  if (!strcmp(mode, "celt")) opus_encoder_ctl(e, OPUS_SET_FORCE_MODE_REQUEST, 1002);
  int bw = !strcmp(bws, "nb") ? OPUS_BANDWIDTH_NARROWBAND : !strcmp(bws, "mb") ? OPUS_BANDWIDTH_MEDIUMBAND
         : !strcmp(bws, "wb") ? OPUS_BANDWIDTH_WIDEBAND : !strcmp(bws, "swb") ? OPUS_BANDWIDTH_SUPERWIDEBAND
         : !strcmp(bws, "fb") ? OPUS_BANDWIDTH_FULLBAND : 0;
  if (bw) { opus_encoder_ctl(e, OPUS_SET_MAX_BANDWIDTH(bw)); opus_encoder_ctl(e, OPUS_SET_BANDWIDTH(bw)); }
  opus_encoder_ctl(e, OPUS_SET_COMPLEXITY(10));
  if (loss) { opus_encoder_ctl(e, OPUS_SET_INBAND_FEC(1)); opus_encoder_ctl(e, OPUS_SET_PACKET_LOSS_PERC(loss)); }
  if (dtx) opus_encoder_ctl(e, OPUS_SET_DTX(1));
  int fs = (int)(48000 * ms / 1000.0 + 0.5);
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  short *pcm = malloc(fs * 2 * ch); unsigned char buf[4000]; long np = 0;
  while (fread(pcm, 2 * ch, fs, in) == (size_t)fs) {
    int n = opus_encode(e, pcm, fs, buf, sizeof buf);
    if (n < 0) { fprintf(stderr, "encode error %d\n", n); return 1; }
    unsigned len = n; fwrite(&len, 4, 1, out); fwrite(buf, 1, n, out); np++;
  }
  fclose(out); fprintf(stderr, "%ld packets\n", np); return 0;
}
