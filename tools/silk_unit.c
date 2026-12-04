/* Per-function checks of the SILK encoder port against plain-C libopus.
 *   silk_unit NAME [ARGS...] < input > output
 * Rust counterpart: `oxopus::silk_enc::unit::run`, driven by tools/silk_unit.sh,
 * which compares the outputs byte for byte. Input/output formats per NAME:
 *   resample OUT_HZ   int16 48 kHz mono in (fed in 10 ms blocks) -> int16 out
 *   vad FS_KHZ MS     int16 frames in -> per frame int32 SA_Q8, tilt_Q15, quality_Q15[4]
 *   lpc ORDER SUBFR NB_SUBFR INTERP MININV   int16/1000 as float, hop nb_subfr*(subfr+order) -> per frame burg A[order] + nrg (f32 bits), NLSF_Q15[order], interp (int32)
 *   nlsf FS_KHZ NB_SUBFR SURVIVORS   as lpc, then process_NLSFs -> per frame interp, NLSF indices[17], NLSFq[16], PredCoef[2][16] (int32)
 *   predcoef FS_KHZ NB_SUBFR SURV LOSS LBRR   find_pred_coefs_FLP on int16/1000 (x) and its first difference (res_pitch),
 *       synthetic gains/lags/signal type -> per frame LTP/LPC outputs (see code)
 *   pitch FS_KHZ NB_SUBFR CX THR1 THR2   int16 as float, hop nb_subfr*5 ms -> per frame int32 voiced, pitch[4], lag, contour, LTPCorr bits
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "main.h"
#include "resampler_structs.h"
#include "main_FLP.h"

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
  if (argc >= 4 && !strcmp(argv[1], "vad")) {
    int fs = atoi(argv[2]), ms = atoi(argv[3]);
    silk_encoder_state *st = calloc(1, sizeof(*st));
    st->fs_kHz = fs; st->frame_length = fs * ms;
    silk_VAD_Init(&st->sVAD);
    const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 2;
    for (size_t p = 0; p + st->frame_length <= ns; p += st->frame_length) {
      silk_VAD_GetSA_Q8_c(st, x + p);
      opus_int32 o[6] = { st->speech_activity_Q8, st->input_tilt_Q15, st->input_quality_bands_Q15[0],
        st->input_quality_bands_Q15[1], st->input_quality_bands_Q15[2], st->input_quality_bands_Q15[3] };
      fwrite(o, 4, 6, stdout);
    }
    return 0;
  }
  if (argc >= 7 && !strcmp(argv[1], "pitch")) {
    int fs = atoi(argv[2]), nb = atoi(argv[3]), cx = atoi(argv[4]);
    float t1 = atof(argv[5]), t2 = atof(argv[6]);
    int flen = (20 + nb * 5) * fs, hop = nb * 5 * fs;
    const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 2;
    float *f = malloc(ns * sizeof(float)); for (size_t i = 0; i < ns; i++) f[i] = x[i];
    float ltp = 0; int prev = 0;
    for (size_t p = 0; p + flen <= ns; p += hop) {
      opus_int pitch[4] = {0}; opus_int16 lag; opus_int8 cont;
      int r = silk_pitch_analysis_core_FLP(f + p, pitch, &lag, &cont, &ltp, prev, t1, t2, fs, cx, nb, 0);
      opus_int32 o[8]; o[0] = r == 0; for (int k = 0; k < 4; k++) o[1 + k] = pitch[k]; o[5] = lag; o[6] = cont; memcpy(&o[7], &ltp, 4);
      fwrite(o, 4, 8, stdout);
      prev = r == 0 ? pitch[nb - 1] : 0;
    }
    return 0;
  }
  if (argc >= 7 && !strcmp(argv[1], "lpc")) {
    int order = atoi(argv[2]), sub = atoi(argv[3]), nb = atoi(argv[4]), interp = atoi(argv[5]);
    float mininv = atof(argv[6]);
    silk_encoder_state *st = calloc(1, sizeof(*st));
    st->predictLPCOrder = order; st->subfr_length = sub; st->nb_subfr = nb;
    st->useInterpolatedNLSFs = interp; st->first_frame_after_reset = 1;
    int flen = nb * (sub + order);
    const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 2;
    float *f = malloc(ns * sizeof(float)); for (size_t i = 0; i < ns; i++) f[i] = x[i] / 1000.0f;
    for (size_t p = 0; p + flen <= ns; p += flen) {
      float A[16]; float nrg = silk_burg_modified_FLP(A, f + p, mininv, sub + order, nb, order, 0);
      opus_int16 nlsf[16];
      silk_find_LPC_FLP(st, nlsf, f + p, mininv, 0);
      opus_int32 o[16 + 1 + 16 + 1]; int k = 0;
      for (int i = 0; i < order; i++) memcpy(&o[k++], &A[i], 4);
      memcpy(&o[k++], &nrg, 4);
      for (int i = 0; i < order; i++) o[k++] = nlsf[i];
      o[k++] = st->indices.NLSFInterpCoef_Q2;
      fwrite(o, 4, k, stdout);
      memcpy(st->prev_NLSFq_Q15, nlsf, sizeof(nlsf)); st->first_frame_after_reset = 0;
    }
    return 0;
  }
  if (argc >= 5 && !strcmp(argv[1], "nlsf")) {
    int fs = atoi(argv[2]), nb = atoi(argv[3]), surv = atoi(argv[4]);
    int order = fs == 16 ? 16 : 10, sub = 5 * fs;
    silk_encoder_state *st = calloc(1, sizeof(*st));
    st->fs_kHz = fs; st->predictLPCOrder = order; st->subfr_length = sub; st->nb_subfr = nb;
    st->useInterpolatedNLSFs = 1; st->first_frame_after_reset = 1; st->NLSF_MSVQ_Survivors = surv;
    st->psNLSF_CB = fs == 16 ? &silk_NLSF_CB_WB : &silk_NLSF_CB_NB_MB;
    int flen = nb * (sub + order);
    const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 2;
    float *f = malloc(ns * sizeof(float)); for (size_t i = 0; i < ns; i++) f[i] = x[i] / 1000.0f;
    int fr = 0;
    for (size_t p = 0; p + flen <= ns; p += flen, fr++) {
      opus_int16 nlsf[16] = {0}, pc[2][16] = {{0}};
      st->speech_activity_Q8 = (fr * 37) & 255; st->indices.signalType = fr % 3;
      silk_find_LPC_FLP(st, nlsf, f + p, 0.01f, 0);
      silk_process_NLSFs(st, pc, nlsf, st->prev_NLSFq_Q15);
      opus_int32 o[1 + 17 + 16 + 32]; int k = 0;
      o[k++] = st->indices.NLSFInterpCoef_Q2;
      for (int i = 0; i < 17; i++) o[k++] = i <= order ? st->indices.NLSFIndices[i] : 0;
      for (int i = 0; i < 16; i++) o[k++] = i < order ? nlsf[i] : 0;
      for (int j = 0; j < 2; j++) for (int i = 0; i < 16; i++) o[k++] = i < order ? pc[j][i] : 0;
      fwrite(o, 4, k, stdout);
      memcpy(st->prev_NLSFq_Q15, nlsf, sizeof(nlsf)); st->first_frame_after_reset = 0;
    }
    return 0;
  }
  if (argc >= 7 && !strcmp(argv[1], "predcoef")) {
    int fs = atoi(argv[2]), nb = atoi(argv[3]), surv = atoi(argv[4]), loss = atoi(argv[5]), lbrr = atoi(argv[6]);
    int order = fs == 16 ? 16 : 10, sub = 5 * fs, flen = nb * sub, hist = 20 * fs;
    silk_encoder_state_FLP *E = calloc(1, sizeof(*E)); silk_encoder_state *st = &E->sCmn;
    st->fs_kHz = fs; st->predictLPCOrder = order; st->subfr_length = sub; st->nb_subfr = nb;
    st->useInterpolatedNLSFs = 1; st->first_frame_after_reset = 1; st->NLSF_MSVQ_Survivors = surv;
    st->psNLSF_CB = fs == 16 ? &silk_NLSF_CB_WB : &silk_NLSF_CB_NB_MB;
    st->PacketLoss_perc = loss; st->LBRR_flag = lbrr; st->nFramesPerPacket = 1; st->ltp_mem_length = 20 * fs;
    const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 2;
    float *f = malloc(ns * sizeof(float)), *g = malloc(ns * sizeof(float));
    for (size_t i = 0; i < ns; i++) { f[i] = x[i] / 1000.0f; g[i] = i ? f[i] - 0.9f * f[i - 1] : f[i]; }
    int fr = 0;
    for (size_t p = hist; p + flen + 16 <= ns; p += flen, fr++) {
      silk_encoder_control_FLP C; memset(&C, 0, sizeof(C));
      for (int k = 0; k < nb; k++) {
        double e = 0; for (int i = 0; i < sub; i++) e += f[p + k * sub + i] * f[p + k * sub + i];
        C.Gains[k] = (float)sqrt(e / sub) + 0.5f + k * 0.01f;
        C.pitchL[k] = 2 * fs + ((fr * 13 + k * 3) % (16 * fs));
      }
      C.coding_quality = (fr % 10) / 10.0f;
      st->speech_activity_Q8 = (fr * 37) & 255; st->indices.signalType = (fr % 4) ? 2 : (fr & 4 ? 1 : 0);
      st->SNR_dB_Q7 = 1500 + (fr * 211) % 3000;
      int cond = fr % 3 == 0 ? 0 : 2;
      silk_find_pred_coefs_FLP(E, &C, g + p, f + p, cond);
      opus_int32 o[200]; int k = 0;
      for (int i = 0; i < nb * 5; i++) memcpy(&o[k++], &C.LTPCoef[i], 4);
      o[k++] = st->indices.PERIndex; for (int i = 0; i < nb; i++) o[k++] = st->indices.LTPIndex[i];
      o[k++] = st->indices.LTP_scaleIndex; o[k++] = st->sum_log_gain_Q7;
      memcpy(&o[k++], &C.LTPredCodGain, 4); memcpy(&o[k++], &C.LTP_scale, 4);
      o[k++] = st->indices.NLSFInterpCoef_Q2; for (int i = 0; i <= order; i++) o[k++] = st->indices.NLSFIndices[i];
      for (int j = 0; j < 2; j++) for (int i = 0; i < order; i++) memcpy(&o[k++], &C.PredCoef[j][i], 4);
      for (int i = 0; i < nb; i++) memcpy(&o[k++], &C.ResNrg[i], 4);
      fwrite(o, 4, k, stdout);
      st->first_frame_after_reset = 0;
    }
    return 0;
  }
  fprintf(stderr, "unknown function\n"); return 2;
}
