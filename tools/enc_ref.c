/* Reference encoder harness: libopus (plain C float build), CELT-only
 * (RESTRICTED_LOWDELAY), fixed configuration so that the packets are a pure
 * function of the input PCM.
 *
 *   enc_ref in.f32 out.pkts channels bitrate complexity frame_ms [vbr|cvbr] [max=BYTES] [lsb=BITS] [app=audio|voip|lowdelay] [force=celt|silk|hybrid] [bw=nb|mb|wb|swb|fb] [fc=1|2] [fcsw=N] [brsw=N:RATE] [fmsw=N]
 *
 * in.f32: 48 kHz interleaved f32le with `channels` channels.
 * out.pkts: u32le length + packet, like the decoder fixtures.
 * Default is CBR; pass "vbr" (or "cvbr") as 7th argument for VBR modes.
 * bitrate may be "auto" (OPUS_AUTO) or "max" (OPUS_BITRATE_MAX). max= is the
 * output buffer size passed as max_data_bytes (default 4000), lsb= the input
 * bit depth (OPUS_SET_LSB_DEPTH, default 24). app=audio leaves bandwidth, signal
 * type and channels to the encoder like opusenc does (default app: RESTRICTED_LOWDELAY,
 * fullband, forced channels); bw=/fc= force bandwidth/channels (lowdelay: fullband/stereo by default); force= sets OPUS_SET_FORCE_MODE (CELT for debugging, SILK/hybrid for the Phase 8 fixtures).
 * The count of non-CELT packets (TOC < 0x80) is printed on stderr when not zero.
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
  int fmsw = 0, fcsw = 0, brsw = 0, br2 = 0, fc = -1, bw = -1, vbr = 0, cvbr = 0, app = OPUS_APPLICATION_RESTRICTED_LOWDELAY, force_mode = 0;
  for (int i = 7; i < argc; i++) {
    if (!strncmp(argv[i], "max=", 4)) maxb = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "lsb=", 4)) lsb = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "app=", 4)) app = !strcmp(argv[i] + 4, "audio") ? OPUS_APPLICATION_AUDIO : !strcmp(argv[i] + 4, "voip") ? OPUS_APPLICATION_VOIP : OPUS_APPLICATION_RESTRICTED_LOWDELAY;
    else if (!strncmp(argv[i], "fc=", 3)) fc = atoi(argv[i] + 3); /* forced channels of a stereo input (lowdelay) */
    else if (!strncmp(argv[i], "fmsw=", 5)) fmsw = atoi(argv[i] + 5); /* flip the forced mode force <-> celt every N frames */
    else if (!strncmp(argv[i], "fcsw=", 5)) fcsw = atoi(argv[i] + 5); /* flip the forced channel count 2 <-> 1 every N frames */
    else if (!strncmp(argv[i], "brsw=", 5)) { brsw = atoi(argv[i] + 5); const char *c = strchr(argv[i], ':'); br2 = c ? atoi(c + 1) : 0; } /* brsw=N:RATE alternates the bitrate every N frames */
    else if (!strncmp(argv[i], "bw=", 3)) bw = !strcmp(argv[i] + 3, "nb") ? OPUS_BANDWIDTH_NARROWBAND : !strcmp(argv[i] + 3, "mb") ? OPUS_BANDWIDTH_MEDIUMBAND : !strcmp(argv[i] + 3, "wb") ? OPUS_BANDWIDTH_WIDEBAND : !strcmp(argv[i] + 3, "swb") ? OPUS_BANDWIDTH_SUPERWIDEBAND : OPUS_BANDWIDTH_FULLBAND;
    else if (!strncmp(argv[i], "force=", 6)) force_mode = !strcmp(argv[i] + 6, "silk") ? 1000 : !strcmp(argv[i] + 6, "hybrid") ? 1001 : 1002; /* MODE_* */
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
  OpusEncoder *e = opus_encoder_create(48000, ch, app, &err);
  if (err) { fprintf(stderr, "create: %d\n", err); return 1; }
  opus_encoder_ctl(e, OPUS_SET_BITRATE(bitrate));
  opus_encoder_ctl(e, OPUS_SET_COMPLEXITY(cx));
  opus_encoder_ctl(e, OPUS_SET_VBR(vbr));
  opus_encoder_ctl(e, OPUS_SET_VBR_CONSTRAINT(cvbr));
  /* app=audio mirrors opusenc: bandwidth, signal type and channel count are left to the encoder */
  if (app == OPUS_APPLICATION_RESTRICTED_LOWDELAY && bw < 0) bw = OPUS_BANDWIDTH_FULLBAND;
  if (app == OPUS_APPLICATION_RESTRICTED_LOWDELAY && fc < 0) fc = 2;
  if (bw >= 0) opus_encoder_ctl(e, OPUS_SET_BANDWIDTH(bw));
  if (app == OPUS_APPLICATION_RESTRICTED_LOWDELAY) opus_encoder_ctl(e, OPUS_SET_MAX_BANDWIDTH(OPUS_BANDWIDTH_FULLBAND));
  if (force_mode) opus_encoder_ctl(e, 11002 /* OPUS_SET_FORCE_MODE */, force_mode);
  opus_encoder_ctl(e, OPUS_SET_SIGNAL(OPUS_AUTO));
  opus_encoder_ctl(e, OPUS_SET_INBAND_FEC(0));
  opus_encoder_ctl(e, OPUS_SET_DTX(0));
  opus_encoder_ctl(e, OPUS_SET_LSB_DEPTH(lsb));
  opus_encoder_ctl(e, OPUS_SET_PACKET_LOSS_PERC(0));
  if (fcsw && fc < 0) fc = 2;
  if (ch == 2 && fc > 0) opus_encoder_ctl(e, OPUS_SET_FORCE_CHANNELS(fc));
  FILE *o = fopen(argv[2], "wb");
  unsigned char *buf = malloc(maxb > 0 ? maxb : 1);
  long frames = 0, non_celt = 0;
  for (long p = 0; p + fs <= n; p += fs) {
    int r = opus_encode_float(e, pcm + (size_t)p * ch, fs, buf, maxb);
    if (r < 0) { fprintf(stderr, "encode: %d\n", r); return 1; }
    uint32_t len = (uint32_t)r;
    fwrite(&len, 4, 1, o); fwrite(buf, 1, r, o);
    frames++;
    if (r > 0 && buf[0] < 0x80) non_celt++;
    if (ch == 2 && fcsw && frames % fcsw == 0) { fc = 3 - fc; opus_encoder_ctl(e, OPUS_SET_FORCE_CHANNELS(fc)); }
    if (fmsw && frames % fmsw == 0) { static int celt = 0; celt = !celt; opus_encoder_ctl(e, 11002, celt ? 1002 : force_mode); }
    if (brsw && frames % brsw == 0) { static int alt = 0; alt = !alt; opus_encoder_ctl(e, OPUS_SET_BITRATE(alt ? br2 : bitrate)); }
  }
  fclose(o);
  fprintf(stderr, "%ld frames\n", frames);
  if (non_celt) fprintf(stderr, "non-celt %ld\n", non_celt);
  return 0;
}
