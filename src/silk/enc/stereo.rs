//! Stereo encoder side of SILK: `stereo_LR_to_MS.c`, `stereo_find_predictor.c`,
//! `stereo_quant_pred.c`, `stereo_encode_pred.c` and `sum_sqr_shift.c`.
//! Fixed-point, bit-exact with libopus; wrapping where C relies on it.

use crate::rangecoder::enc::RangeEncoder;
use crate::silk::decoder::{clz32, div32_varq, rshift_round, sat16, smulbb, smulwb};
use crate::silk::tables::{
    STEREO_ONLY_CODE_MID_ICDF, STEREO_PRED_JOINT_ICDF, STEREO_PRED_QUANT_Q13, UNIFORM3_ICDF, UNIFORM5_ICDF,
};

use super::sigproc::{smlabb, sqrt_approx};
use super::state::MAX_FRAMES_PER_PACKET;

pub(crate) const STEREO_QUANT_SUB_STEPS: usize = 5;
pub(crate) const STEREO_INTERP_LEN_MS: usize = 8;
const LA_SHAPE_MS: i32 = 5;

/// `stereo_enc_state`.
#[derive(Clone, Default)]
pub(crate) struct StereoEncState {
    pub pred_prev_q13: [i16; 2],
    pub s_mid: [i16; 2],
    pub s_side: [i16; 2],
    pub mid_side_amp_q0: [i32; 4],
    pub smth_width_q14: i16,
    pub width_prev_q14: i16,
    pub silent_side_len: i16,
    pub pred_ix: [[[i8; 3]; 2]; MAX_FRAMES_PER_PACKET],
    pub mid_only_flags: [i8; MAX_FRAMES_PER_PACKET],
}

#[inline]
fn lshift(a: i32, s: u32) -> i32 {
    ((a as u32) << s) as i32
}

/// `silk_sum_sqr_shift`: (energy, shift).
pub(crate) fn sum_sqr_shift(x: &[i16]) -> (i32, i32) {
    let len = x.len() as i32;
    let pass = |init: i32, shft: i32| -> i32 {
        let mut nrg = init;
        let mut i = 0;
        while i + 1 < x.len() {
            let mut t = smulbb(x[i] as i32, x[i] as i32) as u32;
            t = t.wrapping_add(smulbb(x[i + 1] as i32, x[i + 1] as i32) as u32);
            nrg = (nrg as u32).wrapping_add(t >> shft) as i32;
            i += 2;
        }
        if i < x.len() {
            let t = smulbb(x[i] as i32, x[i] as i32) as u32;
            nrg = (nrg as u32).wrapping_add(t >> shft) as i32;
        }
        nrg
    };
    let mut shft = 31 - clz32(len);
    let nrg = pass(len, shft);
    shft = (shft + 3 - clz32(nrg)).max(0);
    (pass(0, shft), shft)
}

/// `silk_inner_prod_aligned_scale`.
fn inner_prod_aligned_scale(a: &[i16], b: &[i16], scale: i32) -> i32 {
    let mut sum = 0i32;
    for i in 0..a.len() {
        sum = sum.wrapping_add(smulbb(a[i] as i32, b[i] as i32) >> scale);
    }
    sum
}

/// `silk_stereo_find_predictor`: (predictor Q13, ratio Q14).
pub(crate) fn find_predictor(x: &[i16], y: &[i16], mid_res_amp_q0: &mut [i32], smooth_coef_q16: i32) -> (i32, i32) {
    let (mut nrgx, scale1) = sum_sqr_shift(x);
    let (mut nrgy, scale2) = sum_sqr_shift(y);
    let mut scale = scale1.max(scale2);
    scale += scale & 1;
    nrgy >>= scale - scale2;
    nrgx >>= scale - scale1;
    nrgx = nrgx.max(1);
    let corr = inner_prod_aligned_scale(x, y, scale);
    let mut pred_q13 = div32_varq(corr, nrgx, 13);
    pred_q13 = pred_q13.clamp(-(1 << 14), 1 << 14);
    let pred2_q10 = smulwb(pred_q13, pred_q13);
    let smooth = smooth_coef_q16.max(pred2_q10.abs());
    scale >>= 1;
    mid_res_amp_q0[0] = crate::silk::decoder::smlawb(
        mid_res_amp_q0[0],
        lshift(sqrt_approx(nrgx), scale as u32).wrapping_sub(mid_res_amp_q0[0]),
        smooth,
    );
    nrgy = nrgy.wrapping_sub(lshift(smulwb(corr, pred_q13), 4));
    nrgy = nrgy.wrapping_add(lshift(smulwb(nrgx, pred2_q10), 6));
    mid_res_amp_q0[1] = crate::silk::decoder::smlawb(
        mid_res_amp_q0[1],
        lshift(sqrt_approx(nrgy), scale as u32).wrapping_sub(mid_res_amp_q0[1]),
        smooth,
    );
    let ratio = div32_varq(mid_res_amp_q0[1], mid_res_amp_q0[0].max(1), 14).clamp(0, 32767);
    (pred_q13, ratio)
}

/// `silk_stereo_quant_pred`: quantises both predictors in place and fills `ix`.
pub(crate) fn quant_pred(pred_q13: &mut [i32; 2], ix: &mut [[i8; 3]; 2]) {
    let mut quant_pred_q13 = 0;
    for n in 0..2 {
        let mut err_min = i32::MAX;
        'search: for i in 0..STEREO_PRED_QUANT_Q13.len() - 1 {
            let low = STEREO_PRED_QUANT_Q13[i] as i32;
            let step = smulwb(STEREO_PRED_QUANT_Q13[i + 1] as i32 - low, 6554);
            for j in 0..STEREO_QUANT_SUB_STEPS {
                let lvl = smlabb(low, step, 2 * j as i32 + 1);
                let err = (pred_q13[n] - lvl).abs();
                if err < err_min {
                    err_min = err;
                    quant_pred_q13 = lvl;
                    ix[n][0] = i as i8;
                    ix[n][1] = j as i8;
                } else {
                    break 'search;
                }
            }
        }
        ix[n][2] = ix[n][0] / 3;
        ix[n][0] -= ix[n][2] * 3;
        pred_q13[n] = quant_pred_q13;
    }
    pred_q13[0] -= pred_q13[1];
}

/// `silk_stereo_encode_pred`.
pub(crate) fn encode_pred(enc: &mut RangeEncoder, ix: &[[i8; 3]; 2]) {
    let n = 5 * ix[0][2] as usize + ix[1][2] as usize;
    enc.icdf(n, &STEREO_PRED_JOINT_ICDF, 8);
    for k in 0..2 {
        enc.icdf(ix[k][0] as usize, &UNIFORM3_ICDF, 8);
        enc.icdf(ix[k][1] as usize, &UNIFORM5_ICDF, 8);
    }
}

/// `silk_stereo_encode_mid_only`.
pub(crate) fn encode_mid_only(enc: &mut RangeEncoder, flag: i8) {
    enc.icdf(flag as usize, &STEREO_ONLY_CODE_MID_ICDF, 8);
}

/// `silk_stereo_LR_to_MS`. `x1`/`x2` are the channels' `inputBuf` (C's `x1[-2]`
/// is `x1[0]` here); `x1` becomes mid, `x2` side residual. Returns
/// `mid_side_rates_bps`; `mid_only_flag` and the indices go to `state`'s slot
/// `frame_idx`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lr_to_ms(
    state: &mut StereoEncState,
    x1: &mut [i16],
    x2: &mut [i16],
    frame_idx: usize,
    total_rate_bps: i32,
    prev_speech_act_q8: i32,
    to_mono: bool,
    fs_khz: i32,
    frame_length: usize,
) -> [i32; 2] {
    let fl = frame_length;
    let mut side = [0i16; crate::silk::decoder::MAX_FRAME_LENGTH + 2];
    for n in 0..fl + 2 {
        let sum = x1[n] as i32 + x2[n] as i32;
        let diff = x1[n] as i32 - x2[n] as i32;
        x1[n] = rshift_round(sum, 1) as i16;
        side[n] = sat16(rshift_round(diff, 1)) as i16;
    }
    let mid = x1;
    mid[..2].copy_from_slice(&state.s_mid);
    side[..2].copy_from_slice(&state.s_side);
    state.s_mid.copy_from_slice(&mid[fl..fl + 2]);
    state.s_side.copy_from_slice(&side[fl..fl + 2]);
    let mut lp_mid = [0i16; crate::silk::decoder::MAX_FRAME_LENGTH];
    let mut hp_mid = [0i16; crate::silk::decoder::MAX_FRAME_LENGTH];
    let mut lp_side = [0i16; crate::silk::decoder::MAX_FRAME_LENGTH];
    let mut hp_side = [0i16; crate::silk::decoder::MAX_FRAME_LENGTH];
    for n in 0..fl {
        let s = rshift_round((mid[n] as i32 + mid[n + 2] as i32) + ((mid[n + 1] as i32) << 1), 2);
        lp_mid[n] = s as i16;
        hp_mid[n] = (mid[n + 1] as i32 - s) as i16;
        let s = rshift_round((side[n] as i32 + side[n + 2] as i32) + ((side[n + 1] as i32) << 1), 2);
        lp_side[n] = s as i16;
        hp_side[n] = (side[n + 1] as i32 - s) as i16;
    }
    let is_10ms = fl as i32 == 10 * fs_khz;
    let mut smooth_coef_q16 = if is_10ms { 328 } else { 655 };
    smooth_coef_q16 = smulwb(smulbb(prev_speech_act_q8, prev_speech_act_q8), smooth_coef_q16);
    let (p0, lp_ratio_q14) =
        find_predictor(&lp_mid[..fl], &lp_side[..fl], &mut state.mid_side_amp_q0[0..2], smooth_coef_q16);
    let (p1, hp_ratio_q14) =
        find_predictor(&hp_mid[..fl], &hp_side[..fl], &mut state.mid_side_amp_q0[2..4], smooth_coef_q16);
    let mut pred_q13 = [p0, p1];
    let mut frac_q16 = smlabb(hp_ratio_q14, lp_ratio_q14, 3);
    frac_q16 = frac_q16.min(1 << 16);
    let mut total = total_rate_bps - if is_10ms { 1200 } else { 600 };
    if total < 1 {
        total = 1;
    }
    let min_mid_rate_bps = smlabb(2000, fs_khz, 600);
    let frac_3_q16 = 3 * frac_q16;
    let mut rates = [0i32; 2];
    rates[0] = div32_varq(total, ((8 + 5) << 16) + frac_3_q16, 16 + 3);
    let mut width_q14 = if rates[0] < min_mid_rate_bps {
        rates[0] = min_mid_rate_bps;
        rates[1] = total - rates[0];
        let w =
            div32_varq((rates[1] << 1) - min_mid_rate_bps, smulwb((1 << 16) + frac_3_q16, min_mid_rate_bps), 14 + 2);
        w.clamp(0, 1 << 14)
    } else {
        rates[1] = total - rates[0];
        1 << 14
    };
    state.smth_width_q14 =
        crate::silk::decoder::smlawb(state.smth_width_q14 as i32, width_q14 - state.smth_width_q14 as i32, smooth_coef_q16)
            as i16;
    let mut mid_only = 0i8;
    let smth = state.smth_width_q14 as i32;
    let ix = &mut state.pred_ix[frame_idx];
    if to_mono {
        width_q14 = 0;
        pred_q13 = [0, 0];
        quant_pred(&mut pred_q13, ix);
    } else if state.width_prev_q14 == 0 && (8 * total < 13 * min_mid_rate_bps || smulwb(frac_q16, smth) < 819) {
        pred_q13[0] = smulbb(smth, pred_q13[0]) >> 14;
        pred_q13[1] = smulbb(smth, pred_q13[1]) >> 14;
        quant_pred(&mut pred_q13, ix);
        width_q14 = 0;
        pred_q13 = [0, 0];
        rates = [total, 0];
        mid_only = 1;
    } else if state.width_prev_q14 != 0 && (8 * total < 11 * min_mid_rate_bps || smulwb(frac_q16, smth) < 328) {
        pred_q13[0] = smulbb(smth, pred_q13[0]) >> 14;
        pred_q13[1] = smulbb(smth, pred_q13[1]) >> 14;
        quant_pred(&mut pred_q13, ix);
        width_q14 = 0;
        pred_q13 = [0, 0];
    } else if smth > 15565 {
        quant_pred(&mut pred_q13, ix);
        width_q14 = 1 << 14;
    } else {
        pred_q13[0] = smulbb(smth, pred_q13[0]) >> 14;
        pred_q13[1] = smulbb(smth, pred_q13[1]) >> 14;
        quant_pred(&mut pred_q13, ix);
        width_q14 = smth;
    }
    if mid_only == 1 {
        state.silent_side_len =
            state.silent_side_len.wrapping_add((fl as i32 - STEREO_INTERP_LEN_MS as i32 * fs_khz) as i16);
        if (state.silent_side_len as i32) < LA_SHAPE_MS * fs_khz {
            mid_only = 0;
        } else {
            state.silent_side_len = 10000;
        }
    } else {
        state.silent_side_len = 0;
    }
    if mid_only == 0 && rates[1] < 1 {
        rates[1] = 1;
        rates[0] = 1.max(total - rates[1]);
    }
    state.mid_only_flags[frame_idx] = mid_only;
    // interpolate predictors and subtract the prediction from the side channel
    let mut pred0 = -(state.pred_prev_q13[0] as i32);
    let mut pred1 = -(state.pred_prev_q13[1] as i32);
    let mut w_q24 = lshift(state.width_prev_q14 as i32, 10);
    let denom_q16 = (1i32 << 16) / (STEREO_INTERP_LEN_MS as i32 * fs_khz);
    let delta0 = -rshift_round(smulbb(pred_q13[0] - state.pred_prev_q13[0] as i32, denom_q16), 16);
    let delta1 = -rshift_round(smulbb(pred_q13[1] - state.pred_prev_q13[1] as i32, denom_q16), 16);
    let deltaw_q24 = lshift(smulwb(width_q14 - state.width_prev_q14 as i32, denom_q16), 10);
    let interp = STEREO_INTERP_LEN_MS * fs_khz as usize;
    let one = |w: i32, p0: i32, p1: i32, n: usize| -> i16 {
        let mut sum = lshift(mid[n] as i32 + mid[n + 2] as i32 + ((mid[n + 1] as i32) << 1), 9);
        sum = crate::silk::decoder::smlawb(smulwb(w, side[n + 1] as i32), sum, p0);
        sum = crate::silk::decoder::smlawb(sum, lshift(mid[n + 1] as i32, 11), p1);
        sat16(rshift_round(sum, 8)) as i16
    };
    for n in 0..interp {
        pred0 += delta0;
        pred1 += delta1;
        w_q24 = w_q24.wrapping_add(deltaw_q24);
        x2[n + 1] = one(w_q24, pred0, pred1, n);
    }
    let (pred0, pred1, w_q24) = (-pred_q13[0], -pred_q13[1], lshift(width_q14, 10));
    for n in interp..fl {
        x2[n + 1] = one(w_q24, pred0, pred1, n);
    }
    state.pred_prev_q13 = [pred_q13[0] as i16, pred_q13[1] as i16];
    state.width_prev_q14 = width_q14 as i16;
    rates
}
