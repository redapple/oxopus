/* SILK-layer reference for the fixed-point SILK analysis (docs/FIXED_SILK_PLAN.md):
 * silk_Encode of libopus 1.6.1 called directly (no Opus top level, so no dc_reject /
 * hp_cutoff / tonality analysis in front of SILK).
 *
 *   silk_ref_{fix,fix_stock,flt} FS_KHZ MS CX RATE CBR CH [API_HZ] < in.s16 > out
 *
 * Input: interleaved int16 at API_HZ (default 48000), CH = 1 or 2 channels (coded with the
 * same number of internal channels). FS_KHZ 8/12/16 fixes the internal rate, MS 10/20/40/60.
 * Output, per packet: int32 nBytesOut (silk_Encode's), int32 n, then the n range-coder bytes
 * (SILK writes no raw end bits; their absence is checked).
 *
 * Built by tools/setup_references.sh three times (references/bin):
 *   silk_ref_fix        plain-C fixed build (OPUS_FIXED_POINT, -DOPUS_DISABLE_INTRINSICS=ON):
 *                       the contract of the fixed SILK analysis
 *   silk_ref_fix_stock  fixed build with CMake defaults (-DSTOCK: run-time detected
 *                       SSE4.1/AVX2/NEON integer kernels); must equal silk_ref_fix
 *   silk_ref_flt        the plain-C float build (input k/32768): the default float analysis,
 *                       which checks the harness itself against oxopus today
 * Rust counterpart: `silkunit encode` (silk::enc::unit), same arguments and output.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "main.h"
#include "silk/API.h"
#include "entenc.h"

#ifdef STOCK
int opus_select_arch(void);
#define ARCH opus_select_arch()
#else
#define ARCH 0
#endif

static void P(opus_int32 v) { fwrite(&v, 4, 1, stdout); }

int main(int argc, char **argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: silk_ref_fix FS_KHZ MS CX RATE CBR CH [API_HZ] < in.s16 > out\n");
    return 2;
  }
  int fs = atoi(argv[1]), ms = atoi(argv[2]), cx = atoi(argv[3]), rate = atoi(argv[4]), cbr = atoi(argv[5]),
      ch = atoi(argv[6]), api = argc > 7 ? atoi(argv[7]) : 48000;
  if ((ch != 1 && ch != 2) || (ms != 10 && ms != 20 && ms != 40 && ms != 60)) { fprintf(stderr, "bad args\n"); return 2; }
  size_t cap = 1 << 20, len = 0, r;
  unsigned char *in = malloc(cap);
  while ((r = fread(in + len, 1, cap - len, stdin)) > 0) { len += r; if (len == cap) in = realloc(in, cap *= 2); }
  size_t frames = len / (2 * ch);
#ifdef FIXED_POINT
  const opus_res *x = (const opus_res *)in; /* opus_res is opus_int16 (CMake builds have no ENABLE_RES24) */
#else
  opus_res *x = malloc(frames * ch * sizeof(opus_res) + 1);
  for (size_t i = 0; i < frames * ch; i++) x[i] = INT16TORES(((const opus_int16 *)in)[i]);
#endif

  opus_int sz; silk_Get_Encoder_Size(&sz, ch);
  void *enc = calloc(1, sz);
  silk_EncControlStruct ctl; memset(&ctl, 0, sizeof(ctl));
  if (silk_InitEncoder(enc, ch, ARCH, &ctl)) { fprintf(stderr, "silk_InitEncoder failed\n"); return 1; }
  int fl = api / 1000 * ms;
  unsigned char buf[1275];
  for (size_t p = 0; p + fl <= frames; p += fl) {
    ctl.nChannelsAPI = ctl.nChannelsInternal = ch; ctl.API_sampleRate = api;
    ctl.maxInternalSampleRate = ctl.minInternalSampleRate = ctl.desiredInternalSampleRate = fs * 1000;
    ctl.payloadSize_ms = ms; ctl.bitRate = rate; ctl.complexity = cx; ctl.useCBR = cbr;
    ctl.maxBits = cbr ? rate * ms / 1000 : 1275 * 8;
    ec_enc ec; memset(buf, 0, sizeof(buf)); ec_enc_init(&ec, buf, sizeof(buf));
    opus_int32 nb = 0;
    int e = silk_Encode(enc, &ctl, x + p * ch, fl, &ec, &nb, 0, -1);
    if (e) { fprintf(stderr, "silk_Encode %d at sample %zu\n", e, p); return 1; }
    ec_enc_done(&ec);
    if (ec.error || ec.end_offs) { fprintf(stderr, "range coder error/raw bits at sample %zu\n", p); return 1; }
    P(nb); P((opus_int32)ec.offs); fwrite(buf, 1, ec.offs, stdout);
  }
  return 0;
}
