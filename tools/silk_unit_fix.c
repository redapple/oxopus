/* Per-function checks of the fixed-point SILK analysis port (docs/FIXED_SILK_PLAN.md) against
 * libopus 1.6.1 built with OPUS_FIXED_POINT (references/build-opus-fix).
 *   silk_unit_fix NAME [ARGS...] < input > output
 * Rust counterpart: `silkunit NAME` (silk::enc::unit), driven by `tools/silk_unit.sh --fix`,
 * which compares the outputs byte for byte. Input is int16; outputs are int32 unless noted.
 *   fix_wac WARP_Q16 ORDER LEN     blocks of LEN -> per block corr[ORDER+1], scale
 *                                  (silk_warped_autocorrelation_FIX_c)
 *   fix_autocorr LEN COUNT         blocks of LEN -> per block results[min(LEN,COUNT)], scale (silk_autocorr)
 *   fix_burg SUBFR NB D MININV_Q30 SHIFT   blocks of SUBFR*NB, each sample >> SHIFT -> per block
 *                                  res_nrg, res_nrg_Q, A_Q16[D] (silk_burg_modified_c)
 *   fix_shape FS_KHZ MS CX RATE CBR   control_encoder + control_SNR, then per frame: VAD, the
 *       staging of silk_encode_frame_FIX, synthetic pitch outputs (signal type, LTPCorr_Q15,
 *       pitchL, predGain_Q16; see code) and silk_noise_shape_analysis_FIX with the frame as
 *       pitch residual -> quantOffsetType, input/coding quality, Gains_Q16, AR_Q13 (int16),
 *       LF_shp_Q14, Tilt_Q14, HarmShapeGain_Q14, shape state
 *   fix_pitch FS_KHZ MS CX RATE   control_encoder, then per frame: VAD, staging and
 *       silk_find_pitch_lags_FIX on x_buf -> predGain_Q16, signal type, lag/contour index,
 *       LTPCorr_Q15, pitchL, the residual (int16); then the frame history updates and x_buf
 *       shift of silk_encode_frame_FIX
 *   fix_ltp SUBFR NB   blocks of 300 + NB*SUBFR + 5 (300 samples of history, 5 after: sum_sqr_shift reads LTP_ORDER past each subframe), synthetic lags ->
 *       XXLTP_Q17[NB*25], xXLTP_Q17[NB*5] (silk_find_LTP_FIX)
 *   fix_predcoefs FS_KHZ MS CX RATE   the analysis chain of silk_encode_frame_FIX up to
 *       silk_find_pred_coefs_FIX (VAD, staging, pitch, noise shaping, prediction coefficients),
 *       first frame coded independently, the rest conditionally -> LTP coefficients and indices,
 *       PERIndex, sum_log_gain_Q7, LTPredCodGain_Q7, LTP_scale_Q14, PredCoef_Q12 (int16), NLSF
 *       indices, interp coef, ResNrg, ResNrgQ, prev_NLSFq_Q15
 *   fix_findlpc FS_KHZ NB_SUBFR MININV_Q30   frames of NB_SUBFR * (5 * FS_KHZ + order) ->
 *       per frame interp coef, NLSF_Q15[order] (silk_find_LPC_FIX; interpolation on, first
 *       frame flagged after reset, prev_NLSFq_Q15 = previous output)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "main_FIX.h"
#include "tuning_parameters.h"

static void P(opus_int32 v) { fwrite(&v, 4, 1, stdout); }

static unsigned char *read_all(size_t *n) {
  size_t cap = 1 << 20, len = 0; unsigned char *b = malloc(cap); size_t r;
  while ((r = fread(b + len, 1, cap - len, stdin)) > 0) { len += r; if (len == cap) b = realloc(b, cap *= 2); }
  *n = len; return b;
}

int main(int argc, char **argv) {
  size_t n; unsigned char *in = read_all(&n);
  const opus_int16 *x = (const opus_int16 *)in; size_t ns = n / 2;
  if (argc >= 5 && !strcmp(argv[1], "fix_wac")) {
    int warp = atoi(argv[2]), order = atoi(argv[3]), len = atoi(argv[4]);
    for (size_t p = 0; p + len <= ns; p += len) {
      opus_int32 corr[MAX_SHAPE_LPC_ORDER + 1]; int scale;
      silk_warped_autocorrelation_FIX_c(corr, &scale, x + p, warp, len, order);
      for (int i = 0; i <= order; i++) P(corr[i]);
      P(scale);
    }
    return 0;
  }
  if (argc >= 4 && !strcmp(argv[1], "fix_autocorr")) {
    int len = atoi(argv[2]), count = atoi(argv[3]);
    for (size_t p = 0; p + len <= ns; p += len) {
      opus_int32 r[64]; int scale;
      silk_autocorr(r, &scale, x + p, len, count, 0);
      for (int i = 0; i < (len < count ? len : count); i++) P(r[i]);
      P(scale);
    }
    return 0;
  }
  if (argc >= 7 && !strcmp(argv[1], "fix_burg")) {
    int subfr = atoi(argv[2]), nb = atoi(argv[3]), d = atoi(argv[4]), mininv = atoi(argv[5]), sh = atoi(argv[6]);
    int len = subfr * nb; opus_int16 *b = malloc(len * 2);
    for (size_t p = 0; p + len <= ns; p += len) {
      for (int i = 0; i < len; i++) b[i] = x[p + i] >> sh;
      opus_int32 nrg, a[SILK_MAX_ORDER_LPC]; int q;
      silk_burg_modified_c(&nrg, &q, a, b, mininv, subfr, nb, d, 0);
      P(nrg); P(q); for (int i = 0; i < d; i++) P(a[i]);
    }
    return 0;
  }
  if (argc >= 7 && !strcmp(argv[1], "fix_shape")) {
    int fs = atoi(argv[2]), ms = atoi(argv[3]), cx = atoi(argv[4]), rate = atoi(argv[5]), cbr = atoi(argv[6]);
    silk_encoder_state_FIX *E = calloc(1, sizeof(*E)); silk_encoder_state *st = &E->sCmn;
    silk_init_encoder(E, 0);
    silk_EncControlStruct ec; memset(&ec, 0, sizeof(ec));
    ec.nChannelsAPI = ec.nChannelsInternal = 1; ec.API_sampleRate = 48000;
    ec.maxInternalSampleRate = ec.minInternalSampleRate = ec.desiredInternalSampleRate = fs * 1000;
    ec.payloadSize_ms = ms; ec.bitRate = rate; ec.complexity = cx; ec.useCBR = cbr;
    if (silk_control_encoder(E, &ec, 0, 0, 0)) { fprintf(stderr, "control failed\n"); return 1; }
    silk_control_SNR(st, rate);
    st->useCBR = cbr;
    int fl = st->frame_length, fr = 0;
    for (size_t p = 0; p + fl <= ns; p += fl, fr++) {
      silk_encoder_control_FIX C; memset(&C, 0, sizeof(C));
      memcpy(st->inputBuf + 1, x + p, fl * 2);
      silk_encode_do_VAD_FIX(E, -1);
      st->indices.Seed = st->frameCounter++ & 3;
      opus_int16 *xf = E->x_buf + st->ltp_mem_length;
      silk_LP_variable_cutoff(&st->sLP, st->inputBuf + 1, fl);
      memcpy(xf + LA_SHAPE_MS * fs, st->inputBuf + 1, fl * 2);
      /* synthetic pitch analysis outputs */
      if (st->indices.signalType != TYPE_NO_VOICE_ACTIVITY) st->indices.signalType = fr % 3 ? TYPE_VOICED : TYPE_UNVOICED;
      E->LTPCorr_Q15 = (fr * 7919) % 32768;
      for (int k = 0; k < st->nb_subfr; k++) C.pitchL[k] = 2 * fs + (fr * 13 + k * 5) % (16 * fs);
      C.predGain_Q16 = (1 + fr % 40) << 15;
      silk_noise_shape_analysis_FIX(E, &C, xf, xf, 0);
      int nb = st->nb_subfr;
      P(st->indices.quantOffsetType); P(C.input_quality_Q14); P(C.coding_quality_Q14);
      for (int k = 0; k < nb; k++) P(C.Gains_Q16[k]);
      fwrite(C.AR_Q13, 2, nb * MAX_SHAPE_LPC_ORDER, stdout);
      for (int k = 0; k < nb; k++) { P(C.LF_shp_Q14[k]); P(C.Tilt_Q14[k]); P(C.HarmShapeGain_Q14[k]); }
      P(E->sShape.HarmShapeGain_smth_Q16); P(E->sShape.Tilt_smth_Q16);
      memmove(E->x_buf, &E->x_buf[fl], (st->ltp_mem_length + LA_SHAPE_MS * fs) * sizeof(opus_int16));
    }
    return 0;
  }
  if (argc >= 6 && !strcmp(argv[1], "fix_pitch")) {
    int fs = atoi(argv[2]), ms = atoi(argv[3]), cx = atoi(argv[4]), rate = atoi(argv[5]);
    silk_encoder_state_FIX *E = calloc(1, sizeof(*E)); silk_encoder_state *st = &E->sCmn;
    silk_init_encoder(E, 0);
    silk_EncControlStruct ec; memset(&ec, 0, sizeof(ec));
    ec.nChannelsAPI = ec.nChannelsInternal = 1; ec.API_sampleRate = 48000;
    ec.maxInternalSampleRate = ec.minInternalSampleRate = ec.desiredInternalSampleRate = fs * 1000;
    ec.payloadSize_ms = ms; ec.bitRate = rate; ec.complexity = cx;
    if (silk_control_encoder(E, &ec, 0, 0, 0)) { fprintf(stderr, "control failed\n"); return 1; }
    int fl = st->frame_length;
    int buf_len = st->la_pitch + fl + st->ltp_mem_length;
    for (size_t p = 0; p + fl <= ns; p += fl) {
      silk_encoder_control_FIX C; memset(&C, 0, sizeof(C));
      opus_int16 res[3 * MAX_FRAME_LENGTH];
      memcpy(st->inputBuf + 1, x + p, fl * 2);
      silk_encode_do_VAD_FIX(E, -1);
      st->indices.Seed = st->frameCounter++ & 3;
      silk_LP_variable_cutoff(&st->sLP, st->inputBuf + 1, fl);
      memcpy(E->x_buf + st->ltp_mem_length + LA_SHAPE_MS * fs, st->inputBuf + 1, fl * 2);
      silk_find_pitch_lags_FIX(E, &C, res, E->x_buf, 0);
      P(C.predGain_Q16); P(st->indices.signalType); P(st->indices.lagIndex); P(st->indices.contourIndex);
      P(E->LTPCorr_Q15); for (int k = 0; k < st->nb_subfr; k++) P(C.pitchL[k]);
      fwrite(res, 2, buf_len, stdout);
      st->prevLag = C.pitchL[st->nb_subfr - 1]; st->prevSignalType = st->indices.signalType;
      st->first_frame_after_reset = 0;
      memmove(E->x_buf, &E->x_buf[fl], (st->ltp_mem_length + LA_SHAPE_MS * fs) * sizeof(opus_int16));
    }
    return 0;
  }
  if (argc >= 4 && !strcmp(argv[1], "fix_ltp")) {
    int subfr = atoi(argv[2]), nb = atoi(argv[3]), len = 300 + nb * subfr + LTP_ORDER, blk = 0;
    for (size_t p = 0; p + len <= ns; p += len, blk++) {
      opus_int32 XX[MAX_NB_SUBFR * LTP_ORDER * LTP_ORDER], xX[MAX_NB_SUBFR * LTP_ORDER]; int lag[MAX_NB_SUBFR];
      for (int k = 0; k < nb; k++) lag[k] = 32 + (blk * 37 + k * 11) % 250;
      silk_find_LTP_FIX(XX, xX, x + p + 300, lag, subfr, nb, 0);
      for (int i = 0; i < nb * LTP_ORDER * LTP_ORDER; i++) P(XX[i]);
      for (int i = 0; i < nb * LTP_ORDER; i++) P(xX[i]);
    }
    return 0;
  }
  if (argc >= 6 && !strcmp(argv[1], "fix_predcoefs")) {
    int fs = atoi(argv[2]), ms = atoi(argv[3]), cx = atoi(argv[4]), rate = atoi(argv[5]);
    silk_encoder_state_FIX *E = calloc(1, sizeof(*E)); silk_encoder_state *st = &E->sCmn;
    silk_init_encoder(E, 0);
    silk_EncControlStruct ec; memset(&ec, 0, sizeof(ec));
    ec.nChannelsAPI = ec.nChannelsInternal = 1; ec.API_sampleRate = 48000;
    ec.maxInternalSampleRate = ec.minInternalSampleRate = ec.desiredInternalSampleRate = fs * 1000;
    ec.payloadSize_ms = ms; ec.bitRate = rate; ec.complexity = cx;
    if (silk_control_encoder(E, &ec, 0, 0, 0)) { fprintf(stderr, "control failed\n"); return 1; }
    silk_control_SNR(st, rate);
    int fl = st->frame_length, fr = 0, nb = st->nb_subfr;
    for (size_t p = 0; p + fl <= ns; p += fl, fr++) {
      silk_encoder_control_FIX C; memset(&C, 0, sizeof(C));
      opus_int16 res_pitch[3 * MAX_FRAME_LENGTH];
      memcpy(st->inputBuf + 1, x + p, fl * 2);
      silk_encode_do_VAD_FIX(E, -1);
      st->indices.Seed = st->frameCounter++ & 3;
      opus_int16 *xf = E->x_buf + st->ltp_mem_length;
      silk_LP_variable_cutoff(&st->sLP, st->inputBuf + 1, fl);
      memcpy(xf + LA_SHAPE_MS * fs, st->inputBuf + 1, fl * 2);
      silk_find_pitch_lags_FIX(E, &C, res_pitch, E->x_buf, 0);
      silk_noise_shape_analysis_FIX(E, &C, res_pitch + st->ltp_mem_length, xf, 0);
      silk_find_pred_coefs_FIX(E, &C, res_pitch + st->ltp_mem_length, xf, fr ? CODE_CONDITIONALLY : CODE_INDEPENDENTLY);
      for (int i = 0; i < nb * LTP_ORDER; i++) P(C.LTPCoef_Q14[i]);
      for (int k = 0; k < nb; k++) P(st->indices.LTPIndex[k]);
      P(st->indices.PERIndex); P(st->sum_log_gain_Q7); P(C.LTPredCodGain_Q7); P(C.LTP_scale_Q14); P(st->indices.LTP_scaleIndex);
      fwrite(C.PredCoef_Q12, 2, 2 * MAX_LPC_ORDER, stdout);
      for (int i = 0; i <= st->predictLPCOrder; i++) P(st->indices.NLSFIndices[i]);
      P(st->indices.NLSFInterpCoef_Q2);
      for (int k = 0; k < nb; k++) { P(C.ResNrg[k]); P(C.ResNrgQ[k]); }
      for (int i = 0; i < MAX_LPC_ORDER; i++) P(st->prev_NLSFq_Q15[i]);
      st->prevLag = C.pitchL[nb - 1]; st->prevSignalType = st->indices.signalType;
      st->first_frame_after_reset = 0;
      memmove(E->x_buf, &E->x_buf[fl], (st->ltp_mem_length + LA_SHAPE_MS * fs) * sizeof(opus_int16));
    }
    return 0;
  }
  if (argc >= 5 && !strcmp(argv[1], "fix_findlpc")) {
    int fs = atoi(argv[2]), nb = atoi(argv[3]), mininv = atoi(argv[4]);
    silk_encoder_state *st = calloc(1, sizeof(*st));
    st->predictLPCOrder = fs == 16 ? MAX_LPC_ORDER : MIN_LPC_ORDER;
    st->subfr_length = 5 * fs; st->nb_subfr = nb; st->useInterpolatedNLSFs = 1; st->first_frame_after_reset = 1;
    int order = st->predictLPCOrder, len = nb * (st->subfr_length + order);
    for (size_t p = 0; p + len <= ns; p += len) {
      opus_int16 nlsf[MAX_LPC_ORDER];
      silk_find_LPC_FIX(st, nlsf, x + p, mininv);
      P(st->indices.NLSFInterpCoef_Q2); for (int k = 0; k < order; k++) P(nlsf[k]);
      memcpy(st->prev_NLSFq_Q15, nlsf, sizeof(nlsf)); st->first_frame_after_reset = 0;
    }
    return 0;
  }
  fprintf(stderr, "unknown function\n"); return 2;
}
