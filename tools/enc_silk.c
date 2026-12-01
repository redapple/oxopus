/* Encodes raw s16le mono PCM to length-prefixed Opus packets, forcing SILK-only
   mode (OPUS_SET_FORCE_MODE is a libopus-internal CTL used by its own tests).
   Usage: enc_silk in.s16 out.pkts rate_hz bitrate frame_ms [fec_loss_pct] [dtx] */
#include <stdio.h>
#include <stdlib.h>
#include <opus.h>
#define OPUS_SET_FORCE_MODE_REQUEST 11002
int main(int argc, char **argv) {
  int rate = atoi(argv[3]), br = atoi(argv[4]); double ms = atof(argv[5]);
  int loss = argc > 6 ? atoi(argv[6]) : 0, dtx = argc > 7 ? atoi(argv[7]) : 0;
  int err; OpusEncoder *e = opus_encoder_create(rate, 1, OPUS_APPLICATION_VOIP, &err);
  opus_encoder_ctl(e, OPUS_SET_BITRATE(br));
  opus_encoder_ctl(e, OPUS_SET_FORCE_MODE_REQUEST, 1000);
  int bw = rate == 8000 ? OPUS_BANDWIDTH_NARROWBAND : rate == 12000 ? OPUS_BANDWIDTH_MEDIUMBAND : OPUS_BANDWIDTH_WIDEBAND;
  opus_encoder_ctl(e, OPUS_SET_MAX_BANDWIDTH(bw));
  opus_encoder_ctl(e, OPUS_SET_BANDWIDTH(bw));
  opus_encoder_ctl(e, OPUS_SET_SIGNAL(OPUS_SIGNAL_VOICE));
  opus_encoder_ctl(e, OPUS_SET_COMPLEXITY(10));
  if (loss) { opus_encoder_ctl(e, OPUS_SET_INBAND_FEC(1)); opus_encoder_ctl(e, OPUS_SET_PACKET_LOSS_PERC(loss)); }
  if (dtx) opus_encoder_ctl(e, OPUS_SET_DTX(1));
  int fs = (int)(rate * ms / 1000.0 + 0.5);
  FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
  short *pcm = malloc(fs * 2); unsigned char buf[4000]; long np = 0;
  while (fread(pcm, 2, fs, in) == (size_t)fs) {
    int n = opus_encode(e, pcm, fs, buf, sizeof buf);
    if (n < 0) { fprintf(stderr, "encode error %d\n", n); return 1; }
    unsigned len = n; fwrite(&len, 4, 1, out); fwrite(buf, 1, n, out); np++;
  }
  fclose(out); fprintf(stderr, "%ld packets\n", np); return 0;
}
