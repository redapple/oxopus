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
 *   chain FS_KHZ MS CX RATE [NSQ]   control_encoder + control_SNR, then per frame (int16 input at FS_KHZ):
 *       do_VAD + the analysis half of encode_frame_FLP -> all analysis outputs (see code);
 *       NSQ=1 also runs silk_NSQ_wrapper_FLP and dumps pulses, seed and the NSQ state
 *   silkenc FS_KHZ MS CX RATE CBR   float 48 kHz mono in -> per packet int32 nBytes + 1275-byte range coder buffer
 *   stereo FS_KHZ MS RATE ACT TOMONO   interleaved int16 L/R at the internal rate -> per frame stereo_LR_to_MS outputs, state, both buffers
 *   pitch FS_KHZ NB_SUBFR CX THR1 THR2   int16 as float, hop nb_subfr*5 ms -> per frame int32 voiced, pitch[4], lag, contour, LTPCorr bits
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "main.h"
#include "resampler_structs.h"
#include "main_FLP.h"
#include "silk/API.h"
#include "entenc.h"

static void P(opus_int32 v) { fwrite(&v, 4, 1, stdout); }
static void PF(float v) { fwrite(&v, 4, 1, stdout); }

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
  if (argc >= 6 && !strcmp(argv[1], "chain")) {
    int fs = atoi(argv[2]), ms = atoi(argv[3]), cx = atoi(argv[4]), rate = atoi(argv[5]);
    int do_nsq = argc >= 7 && atoi(argv[6]);
    silk_encoder_state_FLP *E = calloc(1, sizeof(*E)); silk_encoder_state *st = &E->sCmn;
    silk_init_encoder(E, 0);
    silk_EncControlStruct ec; memset(&ec, 0, sizeof(ec));
    ec.nChannelsAPI = ec.nChannelsInternal = 1; ec.API_sampleRate = 48000;
    ec.maxInternalSampleRate = ec.minInternalSampleRate = ec.desiredInternalSampleRate = fs * 1000;
    ec.payloadSize_ms = ms; ec.bitRate = rate; ec.complexity = cx;
    if (silk_control_encoder(E, &ec, 0, 0, 0)) { fprintf(stderr, "control failed\n"); return 1; }
    silk_control_SNR(st, rate);
    const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 2;
    int fl = st->frame_length;
    for (size_t p = 0; p + fl <= ns; p += fl) {
      silk_encoder_control_FLP C; memset(&C, 0, sizeof(C));
      float res_pitch[2 * MAX_FRAME_LENGTH + LA_PITCH_MAX];
      memcpy(st->inputBuf + 1, x + p, fl * 2);
      silk_encode_do_VAD_FLP(E, -1);
      int cond = 0;
      st->indices.Seed = st->frameCounter++ & 3;
      float *xf = E->x_buf + st->ltp_mem_length, *rf = res_pitch + st->ltp_mem_length;
      silk_LP_variable_cutoff(&st->sLP, st->inputBuf + 1, fl);
      silk_short2float_array(xf + LA_SHAPE_MS * fs, st->inputBuf + 1, fl);
      for (int i = 0; i < 8; i++) xf[LA_SHAPE_MS * fs + i * (fl >> 3)] += (1 - (i & 2)) * 1e-6f;
      silk_find_pitch_lags_FLP(E, &C, res_pitch, xf, 0);
      silk_noise_shape_analysis_FLP(E, &C, rf, xf);
      silk_find_pred_coefs_FLP(E, &C, rf, xf, cond);
      silk_process_gains_FLP(E, &C, cond);
      int nb = st->nb_subfr, order = st->predictLPCOrder;
      P(st->speech_activity_Q8); P(st->input_tilt_Q15); P(st->indices.signalType); P(st->indices.quantOffsetType);
      P(st->indices.lagIndex); P(st->indices.contourIndex); for (int k = 0; k < nb; k++) P(C.pitchL[k]);
      PF(E->LTPCorr); PF(C.predGain); PF(C.input_quality); PF(C.coding_quality);
      for (int k = 0; k < nb * MAX_SHAPE_LPC_ORDER; k++) PF(C.AR[k]);
      for (int k = 0; k < nb; k++) { PF(C.LF_MA_shp[k]); PF(C.LF_AR_shp[k]); PF(C.Tilt[k]); PF(C.HarmShapeGain[k]); }
      for (int k = 0; k < nb * 5; k++) PF(C.LTPCoef[k]);
      P(st->indices.PERIndex); for (int k = 0; k < nb; k++) P(st->indices.LTPIndex[k]);
      P(st->indices.LTP_scaleIndex); PF(C.LTP_scale); PF(C.LTPredCodGain); P(st->sum_log_gain_Q7);
      P(st->indices.NLSFInterpCoef_Q2); for (int k = 0; k <= order; k++) P(st->indices.NLSFIndices[k]);
      for (int j = 0; j < 2; j++) for (int k = 0; k < order; k++) PF(C.PredCoef[j][k]);
      for (int k = 0; k < nb; k++) { PF(C.ResNrg[k]); P(st->indices.GainsIndices[k]); PF(C.Gains[k]); P(C.GainsUnq_Q16[k]); }
      PF(C.Lambda); P(C.lastGainIndexPrev); P(E->sShape.LastGainIndex);
      if (do_nsq) {
        silk_NSQ_wrapper_FLP(E, &C, &st->indices, &st->sNSQ, st->pulses, xf);
        silk_nsq_state *N = &st->sNSQ;
        fwrite(st->pulses, 1, fl, stdout); P(st->indices.Seed);
        fwrite(N->xq, 2, st->ltp_mem_length, stdout); fwrite(N->sLTP_shp_Q14, 4, st->ltp_mem_length, stdout);
        fwrite(N->sLPC_Q14, 4, NSQ_LPC_BUF_LENGTH, stdout); fwrite(N->sAR2_Q14, 4, MAX_SHAPE_LPC_ORDER, stdout);
        P(N->sLF_AR_shp_Q14); P(N->sDiff_shp_Q14); P(N->lagPrev); P(N->prev_gain_Q16); P(N->rand_seed); P(N->rewhite_flag);
      }
      memmove(E->x_buf, &E->x_buf[fl], (st->ltp_mem_length + LA_SHAPE_MS * fs) * sizeof(float));
      st->prevLag = C.pitchL[nb - 1]; st->prevSignalType = st->indices.signalType; st->first_frame_after_reset = 0;
    }
    return 0;
  }
  if (argc >= 7 && !strcmp(argv[1], "silkenc")) {
    int fs = atoi(argv[2]), ms = atoi(argv[3]), cx = atoi(argv[4]), rate = atoi(argv[5]), cbr = atoi(argv[6]);
    opus_int32 sz; silk_Get_Encoder_Size(&sz, 1); void *enc = calloc(1, sz);
    silk_EncControlStruct ctl; memset(&ctl, 0, sizeof(ctl));
    silk_InitEncoder(enc, 1, 0, &ctl);
    const float *x = (const float *)in; size_t ns = n / 4; int fl = 48 * ms;
    unsigned char buf[1275];
    for (size_t p = 0; p + fl <= ns; p += fl) {
      ctl.nChannelsAPI = ctl.nChannelsInternal = 1; ctl.API_sampleRate = 48000;
      ctl.maxInternalSampleRate = ctl.minInternalSampleRate = ctl.desiredInternalSampleRate = fs * 1000;
      ctl.payloadSize_ms = ms; ctl.bitRate = rate; ctl.complexity = cx; ctl.useCBR = cbr;
      ctl.maxBits = cbr ? rate * ms / 1000 : 1275 * 8;
      ec_enc ec; memset(buf, 0, sizeof(buf)); ec_enc_init(&ec, buf, sizeof(buf));
      opus_int32 nb = 0;
      int r = silk_Encode(enc, &ctl, x + p, fl, &ec, &nb, 0, -1);
      if (r) { fprintf(stderr, "silk_Encode %d\n", r); return 1; }
      ec_enc_done(&ec);
      P(nb); fwrite(buf, 1, sizeof(buf), stdout);
    }
    return 0;
  }
  if (argc >= 7 && !strcmp(argv[1], "stereo")) {
    int fs = atoi(argv[2]), ms = atoi(argv[3]), rate = atoi(argv[4]), act = atoi(argv[5]), tomono = atoi(argv[6]);
    int fl = fs * ms;
    stereo_enc_state S; memset(&S, 0, sizeof(S));
    S.mid_side_amp_Q0[1] = 1; S.mid_side_amp_Q0[3] = 1; S.smth_width_Q14 = 1 << 14;
    const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 4; int fr = 0;
    opus_int16 *b1 = calloc(fl + 2, 2), *b2 = calloc(fl + 2, 2);
    for (size_t p = 0; p + fl <= ns; p += fl, fr++) {
      for (int i = 0; i < fl; i++) { b1[2 + i] = x[2 * (p + i)]; b2[2 + i] = x[2 * (p + i) + 1]; }
      b1[0] = b1[1] = 77; b2[0] = b2[1] = -33;
      opus_int32 rates[2]; opus_int8 mo;
      silk_stereo_LR_to_MS(&S, b1 + 2, b2 + 2, S.predIx[0], &mo, rates, rate, act, tomono && fr % 7 == 3, fs, fl);
      opus_int32 o[16] = { rates[0], rates[1], mo, S.predIx[0][0][0], S.predIx[0][0][1], S.predIx[0][0][2], S.predIx[0][1][0], S.predIx[0][1][1], S.predIx[0][1][2],
        S.pred_prev_Q13[0], S.pred_prev_Q13[1], S.width_prev_Q14, S.smth_width_Q14, S.silent_side_len, S.mid_side_amp_Q0[0], S.mid_side_amp_Q0[1] };
      fwrite(o, 4, 16, stdout);
      opus_int32 a[2] = { S.mid_side_amp_Q0[2], S.mid_side_amp_Q0[3] }; fwrite(a, 4, 2, stdout);
      fwrite(b1, 2, fl + 2, stdout); fwrite(b2, 2, fl + 2, stdout);
    }
    return 0;
  }
  fprintf(stderr, "unknown function\n"); return 2;
}
