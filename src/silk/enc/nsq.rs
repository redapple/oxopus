//! Noise shaping quantisation (fixed point): `float/wrappers_FLP.c`
//! (`silk_NSQ_wrapper_FLP`), `NSQ.c`, `NSQ_del_dec.c`, `NSQ.h`.

use super::flp::float2int;
use super::sigproc::smlabb;
use super::state::{EncCtrl, EncState, NsqState, MAX_SHAPE_LPC_ORDER, NSQ_LPC_BUF_LENGTH};
use crate::silk::decoder::{lpc_analysis_filter};
use crate::silk::define::{MAX_FRAME_LENGTH, MAX_LPC_ORDER, MAX_NB_SUBFR, MAX_SUB_FRAME_LENGTH};
use crate::silk::fixed::{div32_varq, inverse32_varq, rshift_round, sat16, smlawb, smulbb, smulwb, smulww};
use crate::silk::tables::{LTPSCALES_TABLE_Q14, QUANTIZATION_OFFSETS_Q10};

const LTP_ORDER: usize = 5;
const QUANT_LEVEL_ADJUST_Q10: i32 = 80;
const DECISION_DELAY: usize = 40;
const TYPE_VOICED: i32 = 2;

#[inline(always)]
fn smlawt(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add(((b as i64 * (c >> 16) as i64) >> 16) as i32)
}

#[inline(always)]
fn silk_rand(seed: i32) -> i32 {
    907633515i32.wrapping_add(seed.wrapping_mul(196314165))
}

/// Quantiser inputs in the fixed-point formats of `silk_NSQ_wrapper_FLP`.
pub(crate) struct NsqParams {
    pub pred_coef_q12: [i16; 2 * MAX_LPC_ORDER],
    pub ltp_coef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    pub ar_q13: [i16; MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER],
    pub harm_shape_gain_q14: [i32; MAX_NB_SUBFR],
    pub tilt_q14: [i32; MAX_NB_SUBFR],
    pub lf_shp_q14: [i32; MAX_NB_SUBFR],
    pub gains_q16: [i32; MAX_NB_SUBFR],
    pub pitch_l: [i32; MAX_NB_SUBFR],
    pub lambda_q10: i32,
    pub ltp_scale_q14: i32,
}

impl NsqParams {
    /// The conversions of `silk_NSQ_wrapper_FLP`.
    pub(crate) fn from_ctrl(st: &EncState, c: &EncCtrl) -> Self {
        let nb = st.nb_subfr;
        let mut p = NsqParams {
            pred_coef_q12: [0; 2 * MAX_LPC_ORDER],
            ltp_coef_q14: [0; LTP_ORDER * MAX_NB_SUBFR],
            ar_q13: [0; MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER],
            harm_shape_gain_q14: [0; MAX_NB_SUBFR],
            tilt_q14: [0; MAX_NB_SUBFR],
            lf_shp_q14: [0; MAX_NB_SUBFR],
            gains_q16: [0; MAX_NB_SUBFR],
            pitch_l: c.pitch_l,
            lambda_q10: 0,
            ltp_scale_q14: 0,
        };
        for i in 0..nb {
            for j in 0..st.shaping_lpc_order {
                p.ar_q13[i * MAX_SHAPE_LPC_ORDER + j] = float2int(c.ar[i * MAX_SHAPE_LPC_ORDER + j] * 8192.0f32) as i16;
            }
        }
        for i in 0..nb {
            let ar = float2int(c.lf_ar_shp[i] * 16384.0f32);
            let ma = float2int(c.lf_ma_shp[i] * 16384.0f32);
            p.lf_shp_q14[i] = ((ar as u32) << 16 | ma as u16 as u32) as i32;
            p.tilt_q14[i] = float2int(c.tilt[i] * 16384.0f32);
            p.harm_shape_gain_q14[i] = float2int(c.harm_shape_gain[i] * 16384.0f32);
        }
        p.lambda_q10 = float2int(c.lambda * 1024.0f32);
        for i in 0..nb * LTP_ORDER {
            p.ltp_coef_q14[i] = float2int(c.ltp_coef[i] * 16384.0f32) as i16;
        }
        for j in 0..2 {
            for i in 0..st.predict_lpc_order {
                p.pred_coef_q12[j * MAX_LPC_ORDER + i] = float2int(c.pred_coef[j][i] * 4096.0f32) as i16;
            }
        }
        for i in 0..nb {
            p.gains_q16[i] = float2int(c.gains[i] * 65536.0f32);
        }
        p.ltp_scale_q14 = if st.indices.signal_type == 2 {
            LTPSCALES_TABLE_Q14[st.indices.ltp_scale_index as usize] as i32
        } else {
            0
        };
        p
    }
}

/// `silk_NSQ_wrapper_FLP`: quantises `x` (frame, float) into `st.pulses` and
/// updates `st.nsq` (and `st.indices.seed` for the delayed-decision quantiser).
#[cfg(feature = "devtools")] // the encoder quantises through `frame::rate_loop`
pub(crate) fn nsq_wrapper(st: &mut EncState, c: &EncCtrl, x: &[f32]) {
    let p = NsqParams::from_ctrl(st, c);
    nsq_q0(st, &frame_q0(st, x), &p);
}

/// The frame `x` (float, in `x_buf`) as `silk_NSQ_wrapper_FLP` hands it to the quantiser.
pub(crate) fn frame_q0(st: &EncState, x: &[f32]) -> [i16; MAX_FRAME_LENGTH] {
    let mut x16 = [0i16; MAX_FRAME_LENGTH];
    for i in 0..st.frame_length {
        x16[i] = float2int(x[i]) as i16;
    }
    x16
}

/// `silk_NSQ` / `silk_NSQ_del_dec` on an int16 frame with Q-format parameters: the call of
/// `silk_encode_frame_FIX`, and the body of `silk_NSQ_wrapper_FLP` after its conversions.
pub(crate) fn nsq_q0(st: &mut EncState, x16: &[i16], p: &NsqParams) {
    let mut nsq = std::mem::replace(&mut st.nsq, NsqState::new());
    let mut pulses = [0i8; MAX_FRAME_LENGTH];
    if (st.n_states_delayed_decision == 3 || st.n_states_delayed_decision == 4)
        && (lanes_available() || stock_active() || neon_overflow(st))
    {
        nsq_del_dec_lanes(st, &mut nsq, x16, &mut pulses, p);
    } else if st.n_states_delayed_decision > 1 || st.warping_q16 > 0 {
        nsq_del_dec(st, &mut nsq, x16, &mut pulses, p);
    } else {
        nsq_plain(st, &mut nsq, x16, &mut pulses, p);
    }
    st.nsq = nsq;
    st.pulses[..st.frame_length].copy_from_slice(&pulses[..st.frame_length]);
}

#[inline(always)]
fn short_prediction(buf: &[i32], idx: usize, coef: &[i16], order: usize) -> i32 {
    let mut out = (order >> 1) as i32;
    for j in 0..order {
        out = smlawb(out, buf[idx - j], coef[j] as i32);
    }
    out
}

/// `silk_NSQ_noise_shape_feedback_loop_c`.
#[inline(always)]
fn feedback_loop(data0: i32, data1: &mut [i32], coef: &[i16], order: usize) -> i32 {
    let mut tmp2 = data0;
    let mut tmp1 = data1[0];
    data1[0] = tmp2;
    let mut out = (order >> 1) as i32;
    out = smlawb(out, tmp2, coef[0] as i32);
    let mut j = 2;
    while j < order {
        tmp2 = data1[j - 1];
        data1[j - 1] = tmp1;
        out = smlawb(out, tmp1, coef[j - 1] as i32);
        tmp1 = data1[j];
        data1[j] = tmp2;
        out = smlawb(out, tmp2, coef[j] as i32);
        j += 2;
    }
    data1[order - 1] = tmp1;
    out = smlawb(out, tmp1, coef[order - 1] as i32);
    out.wrapping_shl(1)
}

/// Shared quantiser decision (both NSQ variants): returns (q1_Q10, q2_Q10,
/// rd1, rd2) before the squared-error terms.
#[inline(always)]
fn quant_candidates(r_q10: i32, offset_q10: i32, lambda_q10: i32) -> (i32, i32, i32, i32) {
    let mut q1_q10 = r_q10 - offset_q10;
    let mut q1_q0 = q1_q10 >> 10;
    if lambda_q10 > 2048 {
        let rdo_offset = lambda_q10 / 2 - 512;
        q1_q0 = if q1_q10 > rdo_offset {
            (q1_q10 - rdo_offset) >> 10
        } else if q1_q10 < -rdo_offset {
            (q1_q10 + rdo_offset) >> 10
        } else if q1_q10 < 0 {
            -1
        } else {
            0
        };
    }
    let (q2_q10, rd1, rd2);
    if q1_q0 > 0 {
        q1_q10 = (q1_q0 << 10) - QUANT_LEVEL_ADJUST_Q10 + offset_q10;
        q2_q10 = q1_q10 + 1024;
        rd1 = smulbb(q1_q10, lambda_q10);
        rd2 = smulbb(q2_q10, lambda_q10);
    } else if q1_q0 == 0 {
        q1_q10 = offset_q10;
        q2_q10 = q1_q10 + 1024 - QUANT_LEVEL_ADJUST_Q10;
        rd1 = smulbb(q1_q10, lambda_q10);
        rd2 = smulbb(q2_q10, lambda_q10);
    } else if q1_q0 == -1 {
        q2_q10 = offset_q10;
        q1_q10 = q2_q10 - (1024 - QUANT_LEVEL_ADJUST_Q10);
        rd1 = smulbb(-q1_q10, lambda_q10);
        rd2 = smulbb(q2_q10, lambda_q10);
    } else {
        q1_q10 = (q1_q0 << 10) + QUANT_LEVEL_ADJUST_Q10 + offset_q10;
        q2_q10 = q1_q10 + 1024;
        rd1 = smulbb(-q1_q10, lambda_q10);
        rd2 = smulbb(-q2_q10, lambda_q10);
    }
    (q1_q10, q2_q10, rd1, rd2)
}

fn harm_packed(g: i32) -> i32 {
    (g >> 2) | (((g >> 1) as u32) << 16) as i32
}

/// Re-whitening of the LTP state at the start of a subframe (both variants).
fn rewhiten(st: &EncState, nsq: &NsqState, s_ltp: &mut [i16], a_q12: &[i16], lag: i32, k: usize) {
    let start = st.ltp_mem_length - lag as usize - st.predict_lpc_order - LTP_ORDER / 2;
    let len = st.ltp_mem_length - start;
    lpc_analysis_filter(&mut s_ltp[start..], &nsq.xq[start + k * st.subfr_length..], a_q12, len, st.predict_lpc_order);
}

// ---------------------------------------------------------------------------
// silk_NSQ_c

fn nsq_plain(st: &EncState, nsq: &mut NsqState, x16: &[i16], pulses: &mut [i8], p: &NsqParams) {
    let signal_type = st.indices.signal_type as i32;
    nsq.rand_seed = st.indices.seed as i32;
    let mut lag = nsq.lag_prev;
    let offset_q10 =
        QUANTIZATION_OFFSETS_Q10[(signal_type >> 1) as usize * 2 + st.indices.quant_offset_type as usize] as i32;
    let lsf_interp = st.indices.nlsf_interp_coef_q2 != 4;
    let mut s_ltp_q15 = [0i32; 2 * MAX_FRAME_LENGTH];
    let mut s_ltp = [0i16; 2 * MAX_FRAME_LENGTH];
    let mut x_sc_q10 = [0i32; MAX_SUB_FRAME_LENGTH];
    nsq.s_ltp_shp_buf_idx = st.ltp_mem_length as i32;
    nsq.s_ltp_buf_idx = st.ltp_mem_length as i32;
    let sub = st.subfr_length;
    for k in 0..st.nb_subfr {
        let a_off = ((k >> 1) | (1 - lsf_interp as usize)) * MAX_LPC_ORDER;
        let a_q12 = &p.pred_coef_q12[a_off..a_off + MAX_LPC_ORDER];
        let b_q14 = &p.ltp_coef_q14[k * LTP_ORDER..k * LTP_ORDER + LTP_ORDER];
        let ar = &p.ar_q13[k * MAX_SHAPE_LPC_ORDER..(k + 1) * MAX_SHAPE_LPC_ORDER];
        let hp = harm_packed(p.harm_shape_gain_q14[k]);
        nsq.rewhite_flag = 0;
        if signal_type == TYPE_VOICED {
            lag = p.pitch_l[k];
            if k & (3 - ((lsf_interp as usize) << 1)) == 0 {
                rewhiten(st, nsq, &mut s_ltp, a_q12, lag, k);
                nsq.rewhite_flag = 1;
                nsq.s_ltp_buf_idx = st.ltp_mem_length as i32;
            }
        }
        scale_states(
            st,
            nsq,
            &x16[k * sub..],
            &mut x_sc_q10,
            &s_ltp,
            &mut s_ltp_q15,
            k,
            p,
            signal_type,
            DdStates::None,
        );
        quantizer(
            nsq,
            signal_type,
            &x_sc_q10,
            &mut pulses[k * sub..],
            st.ltp_mem_length + k * sub,
            &mut s_ltp_q15,
            a_q12,
            b_q14,
            ar,
            lag,
            hp,
            p.tilt_q14[k],
            p.lf_shp_q14[k],
            p.gains_q16[k],
            p.lambda_q10,
            offset_q10,
            sub,
            st.shaping_lpc_order,
            st.predict_lpc_order,
        );
    }
    nsq.lag_prev = p.pitch_l[st.nb_subfr - 1];
    let (fl, lm) = (st.frame_length, st.ltp_mem_length);
    nsq.xq.copy_within(fl..fl + lm, 0);
    nsq.s_ltp_shp_q14.copy_within(fl..fl + lm, 0);
}

#[allow(clippy::too_many_arguments)]
fn quantizer(
    nsq: &mut NsqState,
    signal_type: i32,
    x_sc_q10: &[i32],
    pulses: &mut [i8],
    xq_off: usize,
    s_ltp_q15: &mut [i32],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    lag: i32,
    harm_packed_q14: i32,
    tilt_q14: i32,
    lf_shp_q14: i32,
    gain_q16: i32,
    lambda_q10: i32,
    offset_q10: i32,
    length: usize,
    shaping_order: usize,
    predict_order: usize,
) {
    let mut shp_lag = nsq.s_ltp_shp_buf_idx as isize - lag as isize + 1;
    let mut pred_lag = nsq.s_ltp_buf_idx as isize - lag as isize + 2;
    let gain_q10 = gain_q16 >> 6;
    for i in 0..length {
        nsq.rand_seed = silk_rand(nsq.rand_seed);
        let lpc_pred_q10 = short_prediction(&nsq.s_lpc_q14, NSQ_LPC_BUF_LENGTH - 1 + i, a_q12, predict_order);
        let ltp_pred_q13 = if signal_type == TYPE_VOICED {
            let pl = pred_lag as usize;
            let mut v = 2;
            for j in 0..LTP_ORDER {
                v = smlawb(v, s_ltp_q15[pl - j], b_q14[j] as i32);
            }
            pred_lag += 1;
            v
        } else {
            0
        };
        let mut n_ar_q12 = feedback_loop(nsq.s_diff_shp_q14, &mut nsq.s_ar2_q14, ar_shp_q13, shaping_order);
        n_ar_q12 = smlawb(n_ar_q12, nsq.s_lf_ar_shp_q14, tilt_q14);
        let mut n_lf_q12 = smulwb(nsq.s_ltp_shp_q14[nsq.s_ltp_shp_buf_idx as usize - 1], lf_shp_q14);
        n_lf_q12 = smlawt(n_lf_q12, nsq.s_lf_ar_shp_q14, lf_shp_q14);
        let mut tmp1 = (lpc_pred_q10.wrapping_shl(2)).wrapping_sub(n_ar_q12);
        tmp1 = tmp1.wrapping_sub(n_lf_q12);
        if lag > 0 {
            let s = shp_lag as usize;
            let mut n_ltp_q13 = smulwb(nsq.s_ltp_shp_q14[s].saturating_add(nsq.s_ltp_shp_q14[s - 2]), harm_packed_q14);
            n_ltp_q13 = smlawt(n_ltp_q13, nsq.s_ltp_shp_q14[s - 1], harm_packed_q14);
            n_ltp_q13 = n_ltp_q13.wrapping_shl(1);
            shp_lag += 1;
            let tmp2 = ltp_pred_q13.wrapping_sub(n_ltp_q13);
            tmp1 = tmp2.wrapping_add(tmp1.wrapping_shl(1));
            tmp1 = rshift_round(tmp1, 3);
        } else {
            tmp1 = rshift_round(tmp1, 2);
        }
        let mut r_q10 = x_sc_q10[i].wrapping_sub(tmp1);
        if nsq.rand_seed < 0 {
            r_q10 = r_q10.wrapping_neg();
        }
        r_q10 = r_q10.clamp(-(31 << 10), 30 << 10);
        let (mut q1_q10, q2_q10, mut rd1, mut rd2) = quant_candidates(r_q10, offset_q10, lambda_q10);
        rd1 = smlabb(rd1, r_q10 - q1_q10, r_q10 - q1_q10);
        rd2 = smlabb(rd2, r_q10 - q2_q10, r_q10 - q2_q10);
        if rd2 < rd1 {
            q1_q10 = q2_q10;
        }
        pulses[i] = rshift_round(q1_q10, 10) as i8;
        let mut exc_q14 = q1_q10 << 4;
        if nsq.rand_seed < 0 {
            exc_q14 = -exc_q14;
        }
        let lpc_exc_q14 = exc_q14.wrapping_add(ltp_pred_q13.wrapping_shl(1));
        let xq_q14 = lpc_exc_q14.wrapping_add(lpc_pred_q10.wrapping_shl(4));
        nsq.xq[xq_off + i] = sat16(rshift_round(smulww(xq_q14, gain_q10), 8)) as i16;
        nsq.s_lpc_q14[NSQ_LPC_BUF_LENGTH + i] = xq_q14;
        nsq.s_diff_shp_q14 = xq_q14.wrapping_sub(x_sc_q10[i].wrapping_shl(4));
        let s_lf_ar = nsq.s_diff_shp_q14.wrapping_sub(n_ar_q12.wrapping_shl(2));
        nsq.s_lf_ar_shp_q14 = s_lf_ar;
        let bi = nsq.s_ltp_shp_buf_idx as usize;
        nsq.s_ltp_shp_q14[bi] = s_lf_ar.wrapping_sub(n_lf_q12.wrapping_shl(2));
        s_ltp_q15[nsq.s_ltp_buf_idx as usize] = lpc_exc_q14.wrapping_shl(1);
        nsq.s_ltp_shp_buf_idx += 1;
        nsq.s_ltp_buf_idx += 1;
        nsq.rand_seed = nsq.rand_seed.wrapping_add(pulses[i] as i32);
    }
    nsq.s_lpc_q14.copy_within(length..length + NSQ_LPC_BUF_LENGTH, 0);
}

/// `silk_nsq_scale_states` / `silk_nsq_del_dec_scale_states` (the latter
/// when `dd` is given: per-state buffers and the decision delay).
#[allow(clippy::too_many_arguments)]
/// Delayed-decision states seen by `scale_states`: none (plain NSQ), one struct
/// per state, or the lane layout of the 3-4 state path.
enum DdStates<'a> {
    None,
    Aos(&'a mut [DelDec], usize),
    Lanes(&'a mut DdLanes, usize),
}

fn scale_states(
    st: &EncState,
    nsq: &mut NsqState,
    x16: &[i16],
    x_sc_q10: &mut [i32],
    s_ltp: &[i16],
    s_ltp_q15: &mut [i32],
    subfr: usize,
    p: &NsqParams,
    signal_type: i32,
    dd: DdStates,
) {
    let lag = p.pitch_l[subfr];
    let g = p.gains_q16[subfr];
    let mut inv_gain_q31 = inverse32_varq(g.max(1), 47);
    let inv_gain_q26 = if matches!(dd, DdStates::Lanes(..)) && stock_active() {
        sar_round_32(inv_gain_q31, 5)
    } else {
        rshift_round(inv_gain_q31, 5)
    };
    for i in 0..st.subfr_length {
        x_sc_q10[i] = smulww(x16[i] as i32, inv_gain_q26);
    }
    if nsq.rewhite_flag != 0 {
        if subfr == 0 {
            inv_gain_q31 = smulwb(inv_gain_q31, p.ltp_scale_q14) << 2;
        }
        let bi = nsq.s_ltp_buf_idx as usize;
        for i in bi - lag as usize - LTP_ORDER / 2..bi {
            s_ltp_q15[i] = smulwb(inv_gain_q31, s_ltp[i] as i32);
        }
    }
    if g != nsq.prev_gain_q16 {
        let adj = div32_varq(nsq.prev_gain_q16, g, 16);
        let si = nsq.s_ltp_shp_buf_idx as usize;
        for v in &mut nsq.s_ltp_shp_q14[si - st.ltp_mem_length..si] {
            *v = smulww(adj, *v);
        }
        let delay = match &dd {
            DdStates::None => 0,
            DdStates::Aos(_, d) | DdStates::Lanes(_, d) => *d,
        };
        if signal_type == TYPE_VOICED && nsq.rewhite_flag == 0 {
            let bi = nsq.s_ltp_buf_idx as usize;
            for v in &mut s_ltp_q15[bi - lag as usize - LTP_ORDER / 2..bi - delay] {
                *v = smulww(adj, *v);
            }
        }
        match dd {
            DdStates::None => {
                nsq.s_lf_ar_shp_q14 = smulww(adj, nsq.s_lf_ar_shp_q14);
                nsq.s_diff_shp_q14 = smulww(adj, nsq.s_diff_shp_q14);
                for v in &mut nsq.s_lpc_q14[..NSQ_LPC_BUF_LENGTH] {
                    *v = smulww(adj, *v);
                }
                for v in &mut nsq.s_ar2_q14 {
                    *v = smulww(adj, *v);
                }
            }
            DdStates::Lanes(d, _) => {
                // every lane, as the scalar loop does for every state (unused lanes are harmless)
                for l in 0..4 {
                    d.lf_ar[l] = smulww(adj, d.lf_ar[l]);
                    d.diff[l] = smulww(adj, d.diff[l]);
                    for row in &mut d.s_lpc[..NSQ_LPC_BUF_LENGTH] {
                        row[l] = smulww(adj, row[l]);
                    }
                    for row in &mut d.s_ar2 {
                        row[l] = smulww(adj, row[l]);
                    }
                    for i in 0..DECISION_DELAY {
                        d.pred_q15[i][l] = smulww(adj, d.pred_q15[i][l]);
                        d.shape_q14[i][l] = smulww(adj, d.shape_q14[i][l]);
                    }
                }
            }
            DdStates::Aos(states, _) => {
                for d in states {
                    d.lf_ar_q14 = smulww(adj, d.lf_ar_q14);
                    d.diff_q14 = smulww(adj, d.diff_q14);
                    for v in &mut d.s_lpc_q14[..NSQ_LPC_BUF_LENGTH] {
                        *v = smulww(adj, *v);
                    }
                    for v in &mut d.s_ar2_q14 {
                        *v = smulww(adj, *v);
                    }
                    for i in 0..DECISION_DELAY {
                        d.pred_q15[i] = smulww(adj, d.pred_q15[i]);
                        d.shape_q14[i] = smulww(adj, d.shape_q14[i]);
                    }
                }
            }
        }
        nsq.prev_gain_q16 = g;
    }
}

// ---------------------------------------------------------------------------
// silk_NSQ_del_dec_c

/// `NSQ_del_dec_struct`; the `memcpy` from int32 offset `i` in the quantiser
/// is `copy_from(src, i)`.
#[derive(Clone, Copy)]
struct DelDec {
    s_lpc_q14: [i32; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
    rand_state: [i32; DECISION_DELAY],
    q_q10: [i32; DECISION_DELAY],
    xq_q14: [i32; DECISION_DELAY],
    pred_q15: [i32; DECISION_DELAY],
    shape_q14: [i32; DECISION_DELAY],
    s_ar2_q14: [i32; MAX_SHAPE_LPC_ORDER],
    lf_ar_q14: i32,
    diff_q14: i32,
    seed: i32,
    seed_init: i32,
    rd_q10: i32,
}

impl DelDec {
    fn zero() -> Self {
        DelDec {
            s_lpc_q14: [0; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
            rand_state: [0; DECISION_DELAY],
            q_q10: [0; DECISION_DELAY],
            xq_q14: [0; DECISION_DELAY],
            pred_q15: [0; DECISION_DELAY],
            shape_q14: [0; DECISION_DELAY],
            s_ar2_q14: [0; MAX_SHAPE_LPC_ORDER],
            lf_ar_q14: 0,
            diff_q14: 0,
            seed: 0,
            seed_init: 0,
            rd_q10: 0,
        }
    }
    fn copy_from(&mut self, src: &DelDec, i: usize) {
        let lpc = self.s_lpc_q14;
        *self = *src;
        self.s_lpc_q14[..i].copy_from_slice(&lpc[..i]);
    }
}

#[derive(Clone, Copy, Default)]
struct Sample {
    q_q10: i32,
    rd_q10: i32,
    xq_q14: i32,
    lf_ar_q14: i32,
    diff_q14: i32,
    s_ltp_shp_q14: i32,
    lpc_exc_q14: i32,
}

const MAX_DEL_DEC_STATES: usize = 4;

fn nsq_del_dec(st: &mut EncState, nsq: &mut NsqState, x16: &[i16], pulses: &mut [i8], p: &NsqParams) {
    let n_states = st.n_states_delayed_decision;
    let signal_type = st.indices.signal_type as i32;
    let mut lag = nsq.lag_prev;
    let mut dd = [DelDec::zero(); MAX_DEL_DEC_STATES];
    for (k, d) in dd.iter_mut().enumerate().take(n_states) {
        d.seed = (k as i32 + st.indices.seed as i32) & 3;
        d.seed_init = d.seed;
        d.rd_q10 = 0;
        d.lf_ar_q14 = nsq.s_lf_ar_shp_q14;
        d.diff_q14 = nsq.s_diff_shp_q14;
        d.shape_q14[0] = nsq.s_ltp_shp_q14[st.ltp_mem_length - 1];
        d.s_lpc_q14[..NSQ_LPC_BUF_LENGTH].copy_from_slice(&nsq.s_lpc_q14[..NSQ_LPC_BUF_LENGTH]);
        d.s_ar2_q14 = nsq.s_ar2_q14;
    }
    let offset_q10 =
        QUANTIZATION_OFFSETS_Q10[(signal_type >> 1) as usize * 2 + st.indices.quant_offset_type as usize] as i32;
    let mut smpl_buf_idx = 0usize;
    let sub = st.subfr_length;
    let mut decision_delay = DECISION_DELAY.min(sub) as i32;
    if signal_type == TYPE_VOICED {
        for k in 0..st.nb_subfr {
            decision_delay = decision_delay.min(p.pitch_l[k] - LTP_ORDER as i32 / 2 - 1);
        }
    } else if lag > 0 {
        decision_delay = decision_delay.min(lag - LTP_ORDER as i32 / 2 - 1);
    }
    let delay = decision_delay as usize;
    let lsf_interp = st.indices.nlsf_interp_coef_q2 != 4;
    let mut s_ltp_q15 = [0i32; 2 * MAX_FRAME_LENGTH];
    let mut s_ltp = [0i16; 2 * MAX_FRAME_LENGTH];
    let mut x_sc_q10 = [0i32; MAX_SUB_FRAME_LENGTH];
    let mut delayed_gain_q10 = [0i32; DECISION_DELAY];
    let lm = st.ltp_mem_length;
    nsq.s_ltp_shp_buf_idx = lm as i32;
    nsq.s_ltp_buf_idx = lm as i32;
    let mut subfr = 0usize;
    for k in 0..st.nb_subfr {
        let a_off = ((k >> 1) | (1 - lsf_interp as usize)) * MAX_LPC_ORDER;
        let a_q12 = &p.pred_coef_q12[a_off..a_off + MAX_LPC_ORDER];
        let b_q14 = &p.ltp_coef_q14[k * LTP_ORDER..k * LTP_ORDER + LTP_ORDER];
        let ar = &p.ar_q13[k * MAX_SHAPE_LPC_ORDER..(k + 1) * MAX_SHAPE_LPC_ORDER];
        let hp = harm_packed(p.harm_shape_gain_q14[k]);
        nsq.rewhite_flag = 0;
        if signal_type == TYPE_VOICED {
            lag = p.pitch_l[k];
            if k & (3 - ((lsf_interp as usize) << 1)) == 0 {
                if k == 2 {
                    let mut rd_min = dd[0].rd_q10;
                    let mut winner = 0;
                    for (i, d) in dd.iter().enumerate().take(n_states).skip(1) {
                        if d.rd_q10 < rd_min {
                            rd_min = d.rd_q10;
                            winner = i;
                        }
                    }
                    for (i, d) in dd.iter_mut().enumerate().take(n_states) {
                        if i != winner {
                            d.rd_q10 = d.rd_q10.wrapping_add(i32::MAX >> 4);
                        }
                    }
                    let w = &dd[winner];
                    let mut last = smpl_buf_idx + delay;
                    let base = k * sub; // pulses/pxq pointer of this subframe
                    for i in 0..delay {
                        last = (last + DECISION_DELAY - 1) % DECISION_DELAY;
                        pulses[base + i - delay] = rshift_round(w.q_q10[last], 10) as i8;
                        nsq.xq[lm + base + i - delay] =
                            sat16(rshift_round(smulww(w.xq_q14[last], p.gains_q16[1]), 14)) as i16;
                        let si = nsq.s_ltp_shp_buf_idx as usize;
                        nsq.s_ltp_shp_q14[si - delay + i] = w.shape_q14[last];
                    }
                    subfr = 0;
                }
                rewhiten(st, nsq, &mut s_ltp, a_q12, lag, k);
                nsq.s_ltp_buf_idx = lm as i32;
                nsq.rewhite_flag = 1;
            }
        }
        scale_states(
            st,
            nsq,
            &x16[k * sub..],
            &mut x_sc_q10,
            &s_ltp,
            &mut s_ltp_q15,
            k,
            p,
            signal_type,
            DdStates::Aos(&mut dd[..n_states], delay),
        );
        quantizer_del_dec(
            nsq,
            &mut dd[..n_states],
            signal_type,
            &x_sc_q10,
            pulses,
            k * sub,
            lm + k * sub,
            &mut s_ltp_q15,
            &mut delayed_gain_q10,
            a_q12,
            b_q14,
            ar,
            lag,
            hp,
            p.tilt_q14[k],
            p.lf_shp_q14[k],
            p.gains_q16[k],
            p.lambda_q10,
            offset_q10,
            sub,
            subfr,
            st.shaping_lpc_order,
            st.predict_lpc_order,
            st.warping_q16,
            &mut smpl_buf_idx,
            delay,
        );
        subfr += 1;
    }
    let mut rd_min = dd[0].rd_q10;
    let mut winner = 0;
    for (k, d) in dd.iter().enumerate().take(n_states).skip(1) {
        if d.rd_q10 < rd_min {
            rd_min = d.rd_q10;
            winner = k;
        }
    }
    let w = dd[winner];
    st.indices.seed = w.seed_init as i8;
    let mut last = smpl_buf_idx + delay;
    let gain_q10 = p.gains_q16[st.nb_subfr - 1] >> 6;
    let end = st.frame_length; // pulses/pxq pointer after the last subframe
    for i in 0..delay {
        last = (last + DECISION_DELAY - 1) % DECISION_DELAY;
        pulses[end + i - delay] = rshift_round(w.q_q10[last], 10) as i8;
        nsq.xq[lm + end + i - delay] = sat16(rshift_round(smulww(w.xq_q14[last], gain_q10), 8)) as i16;
        let si = nsq.s_ltp_shp_buf_idx as usize;
        nsq.s_ltp_shp_q14[si - delay + i] = w.shape_q14[last];
    }
    nsq.s_lpc_q14[..NSQ_LPC_BUF_LENGTH].copy_from_slice(&w.s_lpc_q14[sub..sub + NSQ_LPC_BUF_LENGTH]);
    nsq.s_ar2_q14 = w.s_ar2_q14;
    nsq.s_lf_ar_shp_q14 = w.lf_ar_q14;
    nsq.s_diff_shp_q14 = w.diff_q14;
    nsq.lag_prev = p.pitch_l[st.nb_subfr - 1];
    let fl = st.frame_length;
    nsq.xq.copy_within(fl..fl + lm, 0);
    nsq.s_ltp_shp_q14.copy_within(fl..fl + lm, 0);
}

#[allow(clippy::too_many_arguments)]
fn quantizer_del_dec(
    nsq: &mut NsqState,
    dd: &mut [DelDec],
    signal_type: i32,
    x_q10: &[i32],
    pulses: &mut [i8],
    p_off: usize,
    xq_off: usize,
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    lag: i32,
    harm_packed_q14: i32,
    tilt_q14: i32,
    lf_shp_q14: i32,
    gain_q16: i32,
    lambda_q10: i32,
    offset_q10: i32,
    length: usize,
    subfr: usize,
    shaping_order: usize,
    predict_order: usize,
    warping_q16: i32,
    smpl_buf_idx: &mut usize,
    delay: usize,
) {
    let n_states = dd.len();
    let mut ss = [[Sample::default(); 2]; MAX_DEL_DEC_STATES];
    let mut shp_lag = nsq.s_ltp_shp_buf_idx as isize - lag as isize + 1;
    let mut pred_lag = nsq.s_ltp_buf_idx as isize - lag as isize + 2;
    let gain_q10 = gain_q16 >> 6;
    for i in 0..length {
        let ltp_pred_q14 = if signal_type == TYPE_VOICED {
            let pl = pred_lag as usize;
            let mut v = 2;
            for j in 0..LTP_ORDER {
                v = smlawb(v, s_ltp_q15[pl - j], b_q14[j] as i32);
            }
            pred_lag += 1;
            v.wrapping_shl(1)
        } else {
            0
        };
        let n_ltp_q14 = if lag > 0 {
            let s = shp_lag as usize;
            let mut v = smulwb(nsq.s_ltp_shp_q14[s].saturating_add(nsq.s_ltp_shp_q14[s - 2]), harm_packed_q14);
            v = smlawt(v, nsq.s_ltp_shp_q14[s - 1], harm_packed_q14);
            shp_lag += 1;
            ltp_pred_q14.wrapping_sub(v.wrapping_shl(2))
        } else {
            0
        };
        for k in 0..n_states {
            let d = &mut dd[k];
            d.seed = silk_rand(d.seed);
            let mut lpc_pred_q14 = short_prediction(&d.s_lpc_q14, NSQ_LPC_BUF_LENGTH - 1 + i, a_q12, predict_order);
            lpc_pred_q14 = lpc_pred_q14.wrapping_shl(4);
            let mut tmp2 = smlawb(d.diff_q14, d.s_ar2_q14[0], warping_q16);
            let mut tmp1 = smlawb(d.s_ar2_q14[0], d.s_ar2_q14[1].wrapping_sub(tmp2), warping_q16);
            d.s_ar2_q14[0] = tmp2;
            let mut n_ar_q14 = (shaping_order >> 1) as i32;
            n_ar_q14 = smlawb(n_ar_q14, tmp2, ar_shp_q13[0] as i32);
            let mut j = 2;
            while j < shaping_order {
                tmp2 = smlawb(d.s_ar2_q14[j - 1], d.s_ar2_q14[j].wrapping_sub(tmp1), warping_q16);
                d.s_ar2_q14[j - 1] = tmp1;
                n_ar_q14 = smlawb(n_ar_q14, tmp1, ar_shp_q13[j - 1] as i32);
                tmp1 = smlawb(d.s_ar2_q14[j], d.s_ar2_q14[j + 1].wrapping_sub(tmp2), warping_q16);
                d.s_ar2_q14[j] = tmp2;
                n_ar_q14 = smlawb(n_ar_q14, tmp2, ar_shp_q13[j] as i32);
                j += 2;
            }
            d.s_ar2_q14[shaping_order - 1] = tmp1;
            n_ar_q14 = smlawb(n_ar_q14, tmp1, ar_shp_q13[shaping_order - 1] as i32);
            n_ar_q14 = n_ar_q14.wrapping_shl(1);
            n_ar_q14 = smlawb(n_ar_q14, d.lf_ar_q14, tilt_q14);
            n_ar_q14 = n_ar_q14.wrapping_shl(2);
            let mut n_lf_q14 = smulwb(d.shape_q14[*smpl_buf_idx], lf_shp_q14);
            n_lf_q14 = smlawt(n_lf_q14, d.lf_ar_q14, lf_shp_q14);
            n_lf_q14 = n_lf_q14.wrapping_shl(2);
            let t1 = n_ar_q14.saturating_add(n_lf_q14);
            let t2 = n_ltp_q14.wrapping_add(lpc_pred_q14);
            let t = rshift_round(t2.saturating_sub(t1), 4);
            let mut r_q10 = x_q10[i].wrapping_sub(t);
            if d.seed < 0 {
                r_q10 = r_q10.wrapping_neg();
            }
            r_q10 = r_q10.clamp(-(31 << 10), 30 << 10);
            let (q1_q10, q2_q10, rd1, rd2) = quant_candidates(r_q10, offset_q10, lambda_q10);
            let rd1 = smlabb(rd1, r_q10 - q1_q10, r_q10 - q1_q10) >> 10;
            let rd2 = smlabb(rd2, r_q10 - q2_q10, r_q10 - q2_q10) >> 10;
            let s = &mut ss[k];
            if rd1 < rd2 {
                s[0].rd_q10 = d.rd_q10.wrapping_add(rd1);
                s[1].rd_q10 = d.rd_q10.wrapping_add(rd2);
                s[0].q_q10 = q1_q10;
                s[1].q_q10 = q2_q10;
            } else {
                s[0].rd_q10 = d.rd_q10.wrapping_add(rd2);
                s[1].rd_q10 = d.rd_q10.wrapping_add(rd1);
                s[0].q_q10 = q2_q10;
                s[1].q_q10 = q1_q10;
            }
            for c in s.iter_mut() {
                let mut exc_q14 = c.q_q10.wrapping_shl(4);
                if d.seed < 0 {
                    exc_q14 = exc_q14.wrapping_neg();
                }
                let lpc_exc_q14 = exc_q14.wrapping_add(ltp_pred_q14);
                let xq_q14 = lpc_exc_q14.wrapping_add(lpc_pred_q14);
                c.diff_q14 = xq_q14.wrapping_sub(x_q10[i].wrapping_shl(4));
                let s_lf_ar = c.diff_q14.wrapping_sub(n_ar_q14);
                c.s_ltp_shp_q14 = s_lf_ar.saturating_sub(n_lf_q14);
                c.lf_ar_q14 = s_lf_ar;
                c.lpc_exc_q14 = lpc_exc_q14;
                c.xq_q14 = xq_q14;
            }
        }
        *smpl_buf_idx = (*smpl_buf_idx + DECISION_DELAY - 1) % DECISION_DELAY;
        let last = (*smpl_buf_idx + delay) % DECISION_DELAY;
        let mut rd_min = ss[0][0].rd_q10;
        let mut winner = 0;
        for k in 1..n_states {
            if ss[k][0].rd_q10 < rd_min {
                rd_min = ss[k][0].rd_q10;
                winner = k;
            }
        }
        let winner_rand = dd[winner].rand_state[last];
        for k in 0..n_states {
            if dd[k].rand_state[last] != winner_rand {
                ss[k][0].rd_q10 = ss[k][0].rd_q10.wrapping_add(i32::MAX >> 4);
                ss[k][1].rd_q10 = ss[k][1].rd_q10.wrapping_add(i32::MAX >> 4);
            }
        }
        let mut rd_max = ss[0][0].rd_q10;
        let mut rd_min = ss[0][1].rd_q10;
        let (mut rd_max_ind, mut rd_min_ind) = (0, 0);
        for k in 1..n_states {
            if ss[k][0].rd_q10 > rd_max {
                rd_max = ss[k][0].rd_q10;
                rd_max_ind = k;
            }
            if ss[k][1].rd_q10 < rd_min {
                rd_min = ss[k][1].rd_q10;
                rd_min_ind = k;
            }
        }
        if rd_min < rd_max {
            let src = dd[rd_min_ind];
            dd[rd_max_ind].copy_from(&src, i);
            ss[rd_max_ind][0] = ss[rd_min_ind][1];
        }
        let w = &dd[winner];
        if subfr > 0 || i >= delay {
            pulses[p_off + i - delay] = rshift_round(w.q_q10[last], 10) as i8;
            nsq.xq[xq_off + i - delay] = sat16(rshift_round(smulww(w.xq_q14[last], delayed_gain_q10[last]), 8)) as i16;
            let si = nsq.s_ltp_shp_buf_idx as usize;
            nsq.s_ltp_shp_q14[si - delay] = w.shape_q14[last];
            s_ltp_q15[nsq.s_ltp_buf_idx as usize - delay] = w.pred_q15[last];
        }
        nsq.s_ltp_shp_buf_idx += 1;
        nsq.s_ltp_buf_idx += 1;
        let sb = *smpl_buf_idx;
        for k in 0..n_states {
            let d = &mut dd[k];
            let s = &ss[k][0];
            d.lf_ar_q14 = s.lf_ar_q14;
            d.diff_q14 = s.diff_q14;
            d.s_lpc_q14[NSQ_LPC_BUF_LENGTH + i] = s.xq_q14;
            d.xq_q14[sb] = s.xq_q14;
            d.q_q10[sb] = s.q_q10;
            d.pred_q15[sb] = s.lpc_exc_q14.wrapping_shl(1);
            d.shape_q14[sb] = s.s_ltp_shp_q14;
            d.seed = d.seed.wrapping_add(rshift_round(s.q_q10, 10));
            d.rand_state[sb] = d.seed;
            d.rd_q10 = s.rd_q10;
        }
        delayed_gain_q10[sb] = gain_q10;
    }
    for d in dd.iter_mut() {
        d.s_lpc_q14.copy_within(length..length + NSQ_LPC_BUF_LENGTH, 0);
    }
}

// ---------------------------------------------------------------------------
// silk_NSQ_del_dec with the delayed-decision states in lanes
// (the layout of libopus `NSQ_del_dec_avx2.c`)
//
// Each row holds one value for each of 4 states, so every per-state step of
// `quantizer_del_dec` becomes a loop over 4 lanes doing exactly the scalar
// integer operations (wrapping/saturating as there), which LLVM turns into
// AVX2 when the body is compiled inside `#[target_feature(enable = "avx2")]`.
// With 3 states the fourth lane is computed but never selected: the winner,
// worst and best searches and the final winner only look at lanes `< n`.

fn stock_active() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::arch::stock_x86::active()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether the quantiser overflows as `silk_NSQ_del_dec_neon` does (3 or 4 states). libopus's C version
/// saturates the feedback sums `n_ar + n_lf`, `pred - feedback` and `lf_ar - n_lf`; its NEON version
/// lets them wrap (`vaddq_s32`), so the two write different packets once these pass 2^31 (seen on
/// loud tones at high rates, docs/FINDINGS.md). The long-term shaping sum is a plain `int` addition in the
/// NEON version, and clang uses that its overflow is undefined to do it in 64 bits: see `shp_sum`.
/// The fast preset has no libopus build to match in SILK and keeps the saturations.
fn neon_overflow(st: &EncState) -> bool {
    crate::arch::stock_x86::arm_fma() && !st.fix.as_ref().is_some_and(|f| f.gain_correction)
}

/// `silk_SMULWB(shp[0] + shp[-2], harm)`: the sum saturates in C, and is exact (64 bits) in clang's
/// build of the NEON version (`neon_overflow`).
#[inline(always)]
fn shp_sum(a: i32, b: i32, harm_packed_q14: i32, wrap: bool) -> i32 {
    if wrap {
        (((a as i64 + b as i64) * (harm_packed_q14 as i16) as i64) >> 16) as i32
    } else {
        smulwb(a.saturating_add(b), harm_packed_q14)
    }
}

/// `silk_sar_round_32` of `NSQ_del_dec_avx2.c`: add half, then shift (wraps near
/// `i32::MAX`, where `silk_RSHIFT_ROUND` does not).
#[inline(always)]
fn sar_round_32(a: i32, bits: u32) -> i32 {
    a.wrapping_add(1 << (bits - 1)) >> bits
}

#[inline(always)]
fn round_q10(q: i32, stock: bool) -> i32 {
    if stock {
        sar_round_32(q, 10)
    } else {
        rshift_round(q, 10)
    }
}

/// The output sample `sat16(round(xq * gain >> (16 + bits)))`: plain C rounds the
/// 32-bit `silk_SMULWW` (which wraps); `NSQ_del_dec_avx2` rounds the full 64-bit
/// product (`silk_sar_round_smulww`) and truncates to 32 bits before saturating.
#[inline(always)]
fn xq_out(xq: i32, gain: i32, bits: u32, stock: bool) -> i16 {
    if stock {
        let t = (xq as i64 * gain as i64).wrapping_add(1i64 << (bits + 15)) >> (bits + 16);
        sat16(t as i32) as i16
    } else {
        sat16(rshift_round(smulww(xq, gain), bits)) as i16
    }
}

/// `rewhiten` with `silk_LPC_analysis_filter_avx2`'s final rounding (`silk_sar_round_32`).
fn rewhiten_stock(st: &EncState, nsq: &NsqState, s_ltp: &mut [i16], a_q12: &[i16], lag: i32, k: usize) {
    let start = st.ltp_mem_length - lag as usize - st.predict_lpc_order - LTP_ORDER / 2;
    let len = st.ltp_mem_length - start;
    let d = st.predict_lpc_order;
    let (out, inp) = (&mut s_ltp[start..], &nsq.xq[start + k * st.subfr_length..]);
    for ix in d..len {
        let mut acc = smulbb(inp[ix - 1] as i32, a_q12[0] as i32);
        for j in 1..d {
            acc = acc.wrapping_add(smulbb(inp[ix - 1 - j] as i32, a_q12[j] as i32));
        }
        let o = ((inp[ix] as i32).wrapping_shl(12)).wrapping_sub(acc);
        out[ix] = sat16(sar_round_32(o, 12)) as i16;
    }
    out[..d].fill(0);
}

/// Lane layout of `DelDec`: `x[row][state]`.
#[cfg_attr(test, derive(Clone))]
struct DdLanes {
    s_lpc: [[i32; 4]; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
    s_ar2: [[i32; 4]; MAX_SHAPE_LPC_ORDER],
    rand_state: [[i32; 4]; DECISION_DELAY],
    q_q10: [[i32; 4]; DECISION_DELAY],
    xq_q14: [[i32; 4]; DECISION_DELAY],
    pred_q15: [[i32; 4]; DECISION_DELAY],
    shape_q14: [[i32; 4]; DECISION_DELAY],
    lf_ar: [i32; 4],
    diff: [i32; 4],
    seed: [i32; 4],
    seed_init: [i32; 4],
    rd: [i32; 4],
    /// `column[k][slot]`: the lane of the delay-line rows (`rand_state`, `q_q10`, `xq_q14`,
    /// `pred_q15`, `shape_q14`) that holds the history of state `k` in `slot`. A state that
    /// continues as a copy of another takes over that state's row of 40 bytes instead of
    /// copying five delay lines (libopus copies them all, for about every second sample). The
    /// newest slot always has `column[k][slot] == k`: every sample writes lane `k` for state `k`.
    column: [[u8; DECISION_DELAY]; 4],
}

impl DdLanes {
    /// The lane of the delay-line row `slot` that holds the history of `state`.
    #[inline(always)]
    fn col(&self, state: usize, slot: usize) -> usize {
        (self.column[state][slot] & 3) as usize
    }

    /// `dd[dst].copy_from(&dd[src], i)`: the whole state except `s_lpc[..i]`; the delay lines
    /// move by `column`, not by copying.
    /// `lf_ar`, `diff` and `rd` are copied too, as the scalar struct copy does,
    /// although the caller overwrites them right after. Of `s_lpc` only the 16 rows
    /// `i..i + NSQ_LPC_BUF_LENGTH` are copied: rows below `i` are not read again, and every row
    /// from `i + NSQ_LPC_BUF_LENGTH` on is written (by each state) before it is read. A fixed
    /// count also keeps the copy loop's exit predictable.
    fn copy_lane(&mut self, dst: usize, src: usize, i: usize) {
        x4::copy_lane([&mut self.s_lpc[i..i + NSQ_LPC_BUF_LENGTH], &mut self.s_ar2], dst, src);
        self.column[dst] = self.column[src];
        self.lf_ar[dst] = self.lf_ar[src];
        self.diff[dst] = self.diff[src];
        self.seed[dst] = self.seed[src];
        self.seed_init[dst] = self.seed_init[src];
        self.rd[dst] = self.rd[src];
    }
}

/// First lane `< n` with the smallest value (strict `<`, as the scalar loops). Branch-free: the
/// compares are data dependent and are mispredicted often, so the winner is selected with masks.
#[inline(always)]
fn lane_argmin(v: &[i32; 4], n: usize) -> usize {
    let (mut best, mut bv) = (0usize, v[0]);
    for k in 1..n {
        let m = ((v[k] < bv) as i32).wrapping_neg();
        bv = (v[k] & m) | (bv & !m);
        best = (k & m as usize) | (best & !(m as usize));
    }
    best
}

/// First lane `< n` with the largest value (strict `>`), branch-free like [`lane_argmin`].
#[inline(always)]
fn lane_argmax(v: &[i32; 4], n: usize) -> usize {
    let (mut best, mut bv) = (0usize, v[0]);
    for k in 1..n {
        let m = ((v[k] > bv) as i32).wrapping_neg();
        bv = (v[k] & m) | (bv & !m);
        best = (k & m as usize) | (best & !(m as usize));
    }
    best
}

#[inline(always)]
fn lanes_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::arch::cpu::avx2()
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::arch::cpu::neon()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// `nsq_del_dec` for 3 or 4 states with the states in lanes.
fn nsq_del_dec_lanes(st: &mut EncState, nsq: &mut NsqState, x16: &[i16], pulses: &mut [i8], p: &NsqParams) {
    let n_states = st.n_states_delayed_decision;
    debug_assert!(n_states == 3 || n_states == 4);
    let stock = stock_active();
    let wrap = neon_overflow(st);
    let signal_type = st.indices.signal_type as i32;
    let mut lag = nsq.lag_prev;
    let mut dd = Box::new(DdLanes {
        s_lpc: [[0; 4]; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
        s_ar2: [[0; 4]; MAX_SHAPE_LPC_ORDER],
        rand_state: [[0; 4]; DECISION_DELAY],
        q_q10: [[0; 4]; DECISION_DELAY],
        xq_q14: [[0; 4]; DECISION_DELAY],
        pred_q15: [[0; 4]; DECISION_DELAY],
        shape_q14: [[0; 4]; DECISION_DELAY],
        lf_ar: [nsq.s_lf_ar_shp_q14; 4],
        diff: [nsq.s_diff_shp_q14; 4],
        seed: [0; 4],
        seed_init: [0; 4],
        rd: [0; 4],
        column: std::array::from_fn(|k| [k as u8; DECISION_DELAY]),
    });
    for k in 0..4 {
        dd.seed[k] = (k as i32 + st.indices.seed as i32) & 3;
        dd.seed_init[k] = dd.seed[k];
        dd.shape_q14[0][k] = nsq.s_ltp_shp_q14[st.ltp_mem_length - 1];
        for j in 0..NSQ_LPC_BUF_LENGTH {
            dd.s_lpc[j][k] = nsq.s_lpc_q14[j];
        }
        for j in 0..MAX_SHAPE_LPC_ORDER {
            dd.s_ar2[j][k] = nsq.s_ar2_q14[j];
        }
    }
    let offset_q10 =
        QUANTIZATION_OFFSETS_Q10[(signal_type >> 1) as usize * 2 + st.indices.quant_offset_type as usize] as i32;
    let mut smpl_buf_idx = 0usize;
    let sub = st.subfr_length;
    let mut decision_delay = DECISION_DELAY.min(sub) as i32;
    if signal_type == TYPE_VOICED {
        for k in 0..st.nb_subfr {
            decision_delay = decision_delay.min(p.pitch_l[k] - LTP_ORDER as i32 / 2 - 1);
        }
    } else if lag > 0 {
        decision_delay = decision_delay.min(lag - LTP_ORDER as i32 / 2 - 1);
    }
    let delay = decision_delay as usize;
    let lsf_interp = st.indices.nlsf_interp_coef_q2 != 4;
    let mut s_ltp_q15 = [0i32; 2 * MAX_FRAME_LENGTH];
    let mut s_ltp = [0i16; 2 * MAX_FRAME_LENGTH];
    let mut x_sc_q10 = [0i32; MAX_SUB_FRAME_LENGTH];
    let mut delayed_gain_q10 = [0i32; DECISION_DELAY];
    let lm = st.ltp_mem_length;
    nsq.s_ltp_shp_buf_idx = lm as i32;
    nsq.s_ltp_buf_idx = lm as i32;
    let mut subfr = 0usize;
    for k in 0..st.nb_subfr {
        let a_off = ((k >> 1) | (1 - lsf_interp as usize)) * MAX_LPC_ORDER;
        let a_q12 = &p.pred_coef_q12[a_off..a_off + MAX_LPC_ORDER];
        let b_q14 = &p.ltp_coef_q14[k * LTP_ORDER..k * LTP_ORDER + LTP_ORDER];
        let ar = &p.ar_q13[k * MAX_SHAPE_LPC_ORDER..(k + 1) * MAX_SHAPE_LPC_ORDER];
        let hp = harm_packed(p.harm_shape_gain_q14[k]);
        nsq.rewhite_flag = 0;
        if signal_type == TYPE_VOICED {
            lag = p.pitch_l[k];
            if k & (3 - ((lsf_interp as usize) << 1)) == 0 {
                if k == 2 {
                    let winner = lane_argmin(&dd.rd, n_states);
                    for i in 0..n_states {
                        if i != winner {
                            dd.rd[i] = dd.rd[i].wrapping_add(i32::MAX >> 4);
                        }
                    }
                    let mut last = smpl_buf_idx + delay;
                    let base = k * sub;
                    for i in 0..delay {
                        last = (last + DECISION_DELAY - 1) % DECISION_DELAY;
                        let c = dd.col(winner, last);
                        pulses[base + i - delay] = round_q10(dd.q_q10[last][c], stock) as i8;
                        nsq.xq[lm + base + i - delay] = xq_out(dd.xq_q14[last][c], p.gains_q16[1], 14, stock);
                        let si = nsq.s_ltp_shp_buf_idx as usize;
                        nsq.s_ltp_shp_q14[si - delay + i] = dd.shape_q14[last][c];
                    }
                    subfr = 0;
                }
                if stock {
                    rewhiten_stock(st, nsq, &mut s_ltp, a_q12, lag, k);
                } else {
                    rewhiten(st, nsq, &mut s_ltp, a_q12, lag, k);
                }
                nsq.s_ltp_buf_idx = lm as i32;
                nsq.rewhite_flag = 1;
            }
        }
        scale_states(
            st,
            nsq,
            &x16[k * sub..],
            &mut x_sc_q10,
            &s_ltp,
            &mut s_ltp_q15,
            k,
            p,
            signal_type,
            DdStates::Lanes(&mut dd, delay),
        );
        let q = QuantArgs {
            signal_type,
            p_off: k * sub,
            xq_off: lm + k * sub,
            lag,
            harm_packed_q14: hp,
            tilt_q14: p.tilt_q14[k],
            lf_shp_q14: p.lf_shp_q14[k],
            gain_q16: p.gains_q16[k],
            lambda_q10: p.lambda_q10,
            offset_q10,
            length: sub,
            subfr,
            shaping_order: st.shaping_lpc_order,
            predict_order: st.predict_lpc_order,
            warping_q16: st.warping_q16,
            delay,
            n_states,
            stock,
            wrap,
        };
        #[cfg(target_arch = "x86_64")]
        // SAFETY: only reached when AVX2 was detected (`lanes_available`).
        unsafe {
            quantizer_lanes_avx2(
                nsq,
                &mut dd,
                &x_sc_q10,
                pulses,
                &mut s_ltp_q15,
                &mut delayed_gain_q10,
                a_q12,
                b_q14,
                ar,
                &q,
                &mut smpl_buf_idx,
            )
        };
        #[cfg(not(target_arch = "x86_64"))]
        quantizer_lanes(
            nsq,
            &mut dd,
            &x_sc_q10,
            pulses,
            &mut s_ltp_q15,
            &mut delayed_gain_q10,
            a_q12,
            b_q14,
            ar,
            &q,
            &mut smpl_buf_idx,
        );
        subfr += 1;
    }
    let winner = lane_argmin(&dd.rd, n_states);
    st.indices.seed = dd.seed_init[winner] as i8;
    let mut last = smpl_buf_idx + delay;
    let gain_q10 = p.gains_q16[st.nb_subfr - 1] >> 6;
    let end = st.frame_length;
    for i in 0..delay {
        last = (last + DECISION_DELAY - 1) % DECISION_DELAY;
        let c = dd.col(winner, last);
        pulses[end + i - delay] = round_q10(dd.q_q10[last][c], stock) as i8;
        nsq.xq[lm + end + i - delay] = xq_out(dd.xq_q14[last][c], gain_q10, 8, stock);
        let si = nsq.s_ltp_shp_buf_idx as usize;
        nsq.s_ltp_shp_q14[si - delay + i] = dd.shape_q14[last][c];
    }
    for j in 0..NSQ_LPC_BUF_LENGTH {
        nsq.s_lpc_q14[j] = dd.s_lpc[sub + j][winner];
    }
    for j in 0..MAX_SHAPE_LPC_ORDER {
        nsq.s_ar2_q14[j] = dd.s_ar2[j][winner];
    }
    nsq.s_lf_ar_shp_q14 = dd.lf_ar[winner];
    nsq.s_diff_shp_q14 = dd.diff[winner];
    nsq.lag_prev = p.pitch_l[st.nb_subfr - 1];
    let fl = st.frame_length;
    nsq.xq.copy_within(fl..fl + lm, 0);
    nsq.s_ltp_shp_q14.copy_within(fl..fl + lm, 0);
}

/// Per-subframe scalars of `quantizer_del_dec`.
struct QuantArgs {
    signal_type: i32,
    p_off: usize,
    xq_off: usize,
    lag: i32,
    harm_packed_q14: i32,
    tilt_q14: i32,
    lf_shp_q14: i32,
    gain_q16: i32,
    lambda_q10: i32,
    offset_q10: i32,
    length: usize,
    subfr: usize,
    shaping_order: usize,
    predict_order: usize,
    warping_q16: i32,
    delay: usize,
    n_states: usize,
    /// Encoder stock x86 mode: the roundings of libopus `NSQ_del_dec_avx2`.
    stock: bool,
    /// Encoder stock arm64 mode: the overflows of libopus `NSQ_del_dec_neon` (`neon_overflow`).
    wrap: bool,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn quantizer_lanes_avx2(
    nsq: &mut NsqState,
    dd: &mut DdLanes,
    x_q10: &[i32],
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    q: &QuantArgs,
    smpl_buf_idx: &mut usize,
) {
    quantizer_lanes(nsq, dd, x_q10, pulses, s_ltp_q15, delayed_gain_q10, a_q12, b_q14, ar_shp_q13, q, smpl_buf_idx)
}

/// `quantizer_del_dec` with the states in lanes; see `DdLanes`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn quantizer_lanes(
    nsq: &mut NsqState,
    dd: &mut DdLanes,
    x_q10: &[i32],
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    q: &QuantArgs,
    smpl_buf_idx: &mut usize,
) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if lanes_available() {
        let done = match q.shaping_order {
            24 => quantizer_regs::<24>(
                nsq, dd, x_q10, pulses, s_ltp_q15, delayed_gain_q10, a_q12, b_q14, ar_shp_q13, q, smpl_buf_idx,
            ),
            20 => quantizer_regs::<20>(
                nsq, dd, x_q10, pulses, s_ltp_q15, delayed_gain_q10, a_q12, b_q14, ar_shp_q13, q, smpl_buf_idx,
            ),
            _ => false,
        };
        if done {
            return;
        }
    }
    quantizer_lanes_any(nsq, dd, x_q10, pulses, s_ltp_q15, delayed_gain_q10, a_q12, b_q14, ar_shp_q13, q, smpl_buf_idx)
}

/// `quantizer_lanes` for every order and any input; the reference of `quantizer_regs`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn quantizer_lanes_any(
    nsq: &mut NsqState,
    dd: &mut DdLanes,
    x_q10: &[i32],
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    q: &QuantArgs,
    smpl_buf_idx: &mut usize,
) {
    let n_states = q.n_states;
    let (shaping_order, predict_order, delay) = (q.shaping_order, q.predict_order, q.delay);
    let mut shp_lag = nsq.s_ltp_shp_buf_idx as isize - q.lag as isize + 1;
    let mut pred_lag = nsq.s_ltp_buf_idx as isize - q.lag as isize + 2;
    let gain_q10 = q.gain_q16 >> 6;
    let a = &a_q12[..predict_order];
    let ar = &ar_shp_q13[..shaping_order];
    // the coefficients are the same for every sample: broadcast them once, not per tap and sample
    let a_cv: [[i32; 8]; 16] = x4::coef_vectors(a);
    let ar_cv: [[i32; 8]; 24] = x4::coef_vectors(ar);
    #[cfg(target_arch = "aarch64")]
    let lanes_ok = lanes_available();
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; the array is 4 lanes.
    let valid = unsafe { std::arch::aarch64::vld1q_u32(VALID_LANES[n_states & 1].as_ptr()) };
    for i in 0..q.length {
        let ltp_pred_q14 = if q.signal_type == TYPE_VOICED {
            let pl = pred_lag as usize;
            let mut v = 2;
            for j in 0..LTP_ORDER {
                v = smlawb(v, s_ltp_q15[pl - j], b_q14[j] as i32);
            }
            pred_lag += 1;
            v.wrapping_shl(1)
        } else {
            0
        };
        let n_ltp_q14 = if q.lag > 0 {
            let s = shp_lag as usize;
            let mut v = shp_sum(nsq.s_ltp_shp_q14[s], nsq.s_ltp_shp_q14[s - 2], q.harm_packed_q14, q.wrap);
            v = smlawt(v, nsq.s_ltp_shp_q14[s - 1], q.harm_packed_q14);
            shp_lag += 1;
            ltp_pred_q14.wrapping_sub(v.wrapping_shl(2))
        } else {
            0
        };
        let xq10 = x_q10[i];
        // --- per-state part, one lane per state
        let base = NSQ_LPC_BUF_LENGTH - 1 + i;
        let lpc_pred = x4::short_prediction(&dd.s_lpc[base + 1 - predict_order..=base], a, &a_cv, predict_order);
        let (n_ar, _) = x4::warped_ar(&mut dd.s_ar2, dd.diff, ar, &ar_cv, shaping_order, q.warping_q16);
        let input = x4::PerStateIn {
            seed: dd.seed,
            lpc_pred,
            n_ar,
            lf_ar: dd.lf_ar,
            shape_now: dd.shape_q14[*smpl_buf_idx],
            rd: dd.rd,
        };
        let c = x4::PerStateConst {
            xq10,
            ltp_pred_q14,
            n_ltp_q14,
            tilt_q14: q.tilt_q14,
            lf_shp_q14: q.lf_shp_q14,
            offset_q10: q.offset_q10,
            lambda_q10: q.lambda_q10,
            stock: q.stock,
            wrap: q.wrap,
        };
        #[cfg(target_arch = "aarch64")]
        if lanes_ok {
            decide_neon(x4::per_state_regs(&input, &c), dd, nsq, pulses, s_ltp_q15, delayed_gain_q10, q, smpl_buf_idx, i, gain_q10, valid);
            continue;
        }
        let x4::PerStateOut {
            seed,
            q: mut ss_q,
            rd: mut ss_rd,
            diff: ss_diff,
            shp: mut ss_shp,
            lf_ar: mut ss_lf_ar,
            exc: mut ss_exc,
            xq: mut ss_xq,
        } = x4::per_state(&input, &c);
        let mut ss_diff = ss_diff;
        dd.seed = seed;
        // --- decisions (lanes < n_states only)
        *smpl_buf_idx = (*smpl_buf_idx + DECISION_DELAY - 1) % DECISION_DELAY;
        let last = (*smpl_buf_idx + delay) % DECISION_DELAY;
        let winner = lane_argmin(&ss_rd[0], n_states);
        let winner_rand = dd.rand_state[last][dd.col(winner, last)];
        for l in 0..n_states {
            if dd.rand_state[last][dd.col(l, last)] != winner_rand {
                ss_rd[0][l] = ss_rd[0][l].wrapping_add(i32::MAX >> 4);
                ss_rd[1][l] = ss_rd[1][l].wrapping_add(i32::MAX >> 4);
            }
        }
        let rd_max_ind = lane_argmax(&ss_rd[0], n_states);
        let rd_min_ind = lane_argmin(&ss_rd[1], n_states);
        if ss_rd[1][rd_min_ind] < ss_rd[0][rd_max_ind] {
            dd.copy_lane(rd_max_ind, rd_min_ind, i);
            let (d, s) = (rd_max_ind, rd_min_ind);
            ss_q[0][d] = ss_q[1][s];
            ss_rd[0][d] = ss_rd[1][s];
            ss_xq[0][d] = ss_xq[1][s];
            ss_lf_ar[0][d] = ss_lf_ar[1][s];
            ss_diff[0][d] = ss_diff[1][s];
            ss_shp[0][d] = ss_shp[1][s];
            ss_exc[0][d] = ss_exc[1][s];
        }
        if q.subfr > 0 || i >= delay {
            let c = dd.col(winner, last);
            pulses[q.p_off + i - delay] = round_q10(dd.q_q10[last][c], q.stock) as i8;
            nsq.xq[q.xq_off + i - delay] = xq_out(dd.xq_q14[last][c], delayed_gain_q10[last], 8, q.stock);
            let si = nsq.s_ltp_shp_buf_idx as usize;
            nsq.s_ltp_shp_q14[si - delay] = dd.shape_q14[last][c];
            s_ltp_q15[nsq.s_ltp_buf_idx as usize - delay] = dd.pred_q15[last][c];
        }
        nsq.s_ltp_shp_buf_idx += 1;
        nsq.s_ltp_buf_idx += 1;
        let sb = *smpl_buf_idx;
        dd.lf_ar = ss_lf_ar[0];
        dd.diff = ss_diff[0];
        dd.s_lpc[NSQ_LPC_BUF_LENGTH + i] = ss_xq[0];
        dd.xq_q14[sb] = ss_xq[0];
        dd.q_q10[sb] = ss_q[0];
        let mut seed = dd.seed;
        // one 16-byte store: copy_lane reloads two rows at a time, and a 32-byte load that spans
        // several narrower stores cannot be forwarded (a stall per copy)
        let mut row = [0i32; 4];
        for l in 0..4 {
            row[l] = ss_exc[0][l].wrapping_shl(1);
        }
        dd.pred_q15[sb] = row;
        for l in 0..4 {
            seed[l] = seed[l].wrapping_add(round_q10(ss_q[0][l], q.stock));
        }
        dd.seed = seed;
        dd.shape_q14[sb] = ss_shp[0];
        dd.rand_state[sb] = seed;
        for k in 0..4 {
            dd.column[k][sb] = k as u8;
        }
        dd.rd = ss_rd[0];
        delayed_gain_q10[sb] = gain_q10;
    }
    let len = q.length;
    dd.s_lpc.copy_within(len..len + NSQ_LPC_BUF_LENGTH, 0);
}

/// Lanes below `n_states` (3 or 4), indexed by `n_states & 1`: 4 -> all four, 3 -> the first three.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const VALID_LANES: [[u32; 4]; 2] = [[u32::MAX; 4], [u32::MAX, u32::MAX, u32::MAX, 0]];

/// Byte permutations for `decide_neon`: entry `4 * dst + src` keeps every lane but `dst`, which takes
/// lane `src` of the first register (`TWO == false`) or of a second one (`TWO == true`, indices 16..);
/// entry `IDENTITY_PERM` (16) keeps every lane.
#[cfg(target_arch = "aarch64")]
const fn lane_perms<const TWO: bool>() -> [[u8; 16]; 17] {
    let mut t = [[0u8; 16]; 17];
    let mut b = 0;
    while b < 16 {
        t[IDENTITY_PERM][b] = b as u8;
        b += 1;
    }
    let mut d = 0;
    while d < 4 {
        let mut s = 0;
        while s < 4 {
            let mut b = 0;
            while b < 16 {
                let mut v = b as u8;
                if b / 4 == d {
                    v = (4 * s + b % 4 + if TWO { 16 } else { 0 }) as u8;
                }
                t[4 * d + s][b] = v;
                b += 1;
            }
            s += 1;
        }
        d += 1;
    }
    t
}
#[cfg(target_arch = "aarch64")]
static PERM_ONE: [[u8; 16]; 17] = lane_perms::<false>();
#[cfg(target_arch = "aarch64")]
static PERM_TWO: [[u8; 16]; 17] = lane_perms::<true>();
/// The entry of `PERM_ONE` / `PERM_TWO` that keeps every lane.
#[cfg(target_arch = "aarch64")]
const IDENTITY_PERM: usize = 16;

/// The decision step of `quantizer_lanes` with every per-state vector kept in registers: the same
/// choices as the scalar tail, but no round trip through `[i32; 4]` arrays (the 4-byte stores of the
/// replacement and the 16-byte reloads that follow them cannot be forwarded).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decide_neon(
    r: x4::PerStateRegs,
    dd: &mut DdLanes,
    nsq: &mut NsqState,
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
    q: &QuantArgs,
    smpl_buf_idx: &mut usize,
    i: usize,
    gain_q10: i32,
    valid: std::arch::aarch64::uint32x4_t,
) {
    use std::arch::aarch64::*;
    // First lane whose compare mask is set.
    #[inline(always)]
    unsafe fn first_lane(eq: uint32x4_t) -> usize {
        const BIT: [u32; 4] = [1, 2, 4, 8];
        vaddvq_u32(vandq_u32(eq, vld1q_u32(BIT.as_ptr()))).trailing_zeros() as usize
    }
    // (first lane of the minimum, the minimum) over the valid lanes.
    #[inline(always)]
    unsafe fn argmin_v(v: int32x4_t, valid: uint32x4_t) -> (usize, i32) {
        let m = vbslq_s32(valid, v, vdupq_n_s32(i32::MAX));
        let mn = vminvq_s32(m);
        (first_lane(vceqq_s32(m, vdupq_n_s32(mn))), mn)
    }
    #[inline(always)]
    unsafe fn argmax_v(v: int32x4_t, valid: uint32x4_t) -> (usize, i32) {
        let m = vbslq_s32(valid, v, vdupq_n_s32(i32::MIN));
        let mx = vmaxvq_s32(m);
        (first_lane(vceqq_s32(m, vdupq_n_s32(mx))), mx)
    }
    // `a` with lane `dst` replaced by lane `src` of `b` (the permutation `idx` of `PERM_TWO`).
    #[inline(always)]
    unsafe fn merge(a: int32x4_t, b: int32x4_t, idx: uint8x16_t) -> int32x4_t {
        let t = uint8x16x2_t(vreinterpretq_u8_s32(a), vreinterpretq_u8_s32(b));
        vreinterpretq_s32_u8(vqtbl2q_u8(t, idx))
    }
    // SAFETY: NEON is baseline on aarch64; the lane indices are below 4 (`first_lane` of a 4-lane mask
    // with a valid lane set), and every pointer is a local or a row of `dd`.
    unsafe {
        let delay = q.delay;
        // the `% DECISION_DELAY` of the scalar code as compares: both sums are below 2 * DECISION_DELAY
        let sb = if *smpl_buf_idx == 0 { DECISION_DELAY - 1 } else { *smpl_buf_idx - 1 };
        *smpl_buf_idx = sb;
        let last = if sb + delay >= DECISION_DELAY { sb + delay - DECISION_DELAY } else { sb + delay };
        let (mut q0, mut rd0, mut xq0, mut lf0, mut diff0, mut shp0, mut exc0) =
            (r.q[0], r.rd[0], r.xq[0], r.lf_ar[0], r.diff[0], r.shp[0], r.exc[0]);
        let mut rd1 = r.rd[1];
        let mut seed = r.seed;
        let (winner, _) = argmin_v(rd0, valid);
        let winner_rand = dd.rand_state[last][dd.col(winner, last)];
        let row = [
            dd.rand_state[last][dd.col(0, last)],
            dd.rand_state[last][dd.col(1, last)],
            dd.rand_state[last][dd.col(2, last)],
            dd.rand_state[last][dd.col(3, last)],
        ];
        let differs = vandq_u32(vmvnq_u32(vceqq_s32(vld1q_s32(row.as_ptr()), vdupq_n_s32(winner_rand))), valid);
        let add = vandq_s32(vreinterpretq_s32_u32(differs), vdupq_n_s32(i32::MAX >> 4));
        rd0 = vaddq_s32(rd0, add);
        rd1 = vaddq_s32(rd1, add);
        let (rd_max_ind, rd0_max) = argmax_v(rd0, valid);
        let (rd_min_ind, rd1_min) = argmin_v(rd1, valid);
        if rd1_min < rd0_max {
            let (d, s) = (rd_max_ind, rd_min_ind);
            x4::copy_lane([&mut dd.s_lpc[i..i + NSQ_LPC_BUF_LENGTH], &mut dd.s_ar2], d, s);
            dd.column[d] = dd.column[s];
            dd.seed_init[d] = dd.seed_init[s];
            let two = vld1q_u8(PERM_TWO[4 * d + s].as_ptr());
            let one = vld1q_u8(PERM_ONE[4 * d + s].as_ptr());
            q0 = merge(q0, r.q[1], two);
            rd0 = merge(rd0, rd1, two);
            xq0 = merge(xq0, r.xq[1], two);
            lf0 = merge(lf0, r.lf_ar[1], two);
            diff0 = merge(diff0, r.diff[1], two);
            shp0 = merge(shp0, r.shp[1], two);
            exc0 = merge(exc0, r.exc[1], two);
            // the state that continues as a copy also continues from the other's seed
            seed = vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(seed), one));
        }
        if q.subfr > 0 || i >= delay {
            let c = dd.col(winner, last);
            pulses[q.p_off + i - delay] = round_q10(dd.q_q10[last][c], q.stock) as i8;
            nsq.xq[q.xq_off + i - delay] = xq_out(dd.xq_q14[last][c], delayed_gain_q10[last], 8, q.stock);
            let si = nsq.s_ltp_shp_buf_idx as usize;
            nsq.s_ltp_shp_q14[si - delay] = dd.shape_q14[last][c];
            s_ltp_q15[nsq.s_ltp_buf_idx as usize - delay] = dd.pred_q15[last][c];
        }
        nsq.s_ltp_shp_buf_idx += 1;
        nsq.s_ltp_buf_idx += 1;
        // silk_rand's next seed: add the rounded level (`(q + 512) >> 10`, the same for both rounding modes
        // on these small values)
        seed = vaddq_s32(seed, vrshrq_n_s32::<10>(q0));
        vst1q_s32(dd.lf_ar.as_mut_ptr(), lf0);
        vst1q_s32(dd.diff.as_mut_ptr(), diff0);
        vst1q_s32(dd.s_lpc[NSQ_LPC_BUF_LENGTH + i].as_mut_ptr(), xq0);
        vst1q_s32(dd.xq_q14[sb].as_mut_ptr(), xq0);
        vst1q_s32(dd.q_q10[sb].as_mut_ptr(), q0);
        vst1q_s32(dd.pred_q15[sb].as_mut_ptr(), vshlq_n_s32::<1>(exc0));
        vst1q_s32(dd.shape_q14[sb].as_mut_ptr(), shp0);
        vst1q_s32(dd.rand_state[sb].as_mut_ptr(), seed);
        vst1q_s32(dd.seed.as_mut_ptr(), seed);
        vst1q_s32(dd.rd.as_mut_ptr(), rd0);
        for k in 0..4 {
            dd.column[k][sb] = k as u8;
        }
        delayed_gain_q10[sb] = gain_q10;
    }
}

/// `quantizer_lanes` with the states in vector registers, for shaping order `O` (20 or 24, the orders
/// with 3 or 4 states): AVX2 on x86-64, NEON on aarch64.
/// Returns `false`, with nothing changed, for inputs outside the ranges below, which no real signal
/// reaches; `quantizer_lanes_any` takes those.
///
/// The loop is bound by the chain from one sample's survivor choice through the warped shaping
/// filter and the level decision to the next choice, so everything on that chain is laid out for latency:
/// - The filter's `O` rows stay in registers; a survivor copy is one `TBL` per row.
/// - Levels are found on sign and magnitude. With `q` the residual minus the offset, `v` =
///   `|q|` less the rate-distortion offset (saturating at 0) and `v & !1023` = 1024 x the inner
///   level: the two candidates are `±(inner - 80 if not zero)` and `±(inner + 944)`, plus the offset, for
///   both signs and with or without the rate-distortion offset (0 up to a lambda of 2048).
/// - A state's cost is `4 * rd + lane` (unsigned, rd relative to the subframe's lowest), so minima
///   are unique, equal costs go to the first lane as in the scalar code, and the lane is read off
///   the minimum. The highest cost uses `3 - lane` for the same reason.
/// - Only the level and `diff` are computed for both candidates. The other outputs follow from the
///   chosen `diff`.
/// - The filter's first `FIRST` taps run for both candidates of every state while the survivors are
///   still being chosen; each state then picks its own.
///
/// Ranges: a sample adds less than 1.4e6 to a cost, and at most 4 penalties of `i32::MAX >> 4`
/// can pile up on a state before it is the worst one and gets replaced, so from a spread of
/// 4.5e8 the costs stay below 2^30.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn quantizer_regs<const O: usize>(
    nsq: &mut NsqState,
    dd: &mut DdLanes,
    x_q10: &[i32],
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    q: &QuantArgs,
    smpl_buf_idx: &mut usize,
) -> bool {
    let x_q10 = &x_q10[..q.length];
    assert!(
        q.predict_order <= 16
            && a_q12.len() >= q.predict_order
            && q.shaping_order == O
            && ar_shp_q13.len() >= O
            && O.is_multiple_of(2)
            && O <= MAX_SHAPE_LPC_ORDER
            && (q.n_states == 3 || q.n_states == 4)
    );
    let Some(costs) = tagged_costs(dd, x_q10, q) else { return false };
    #[cfg(target_arch = "x86_64")]
    {
        assert!(lanes_available());
        // SAFETY: AVX2 checked.
        unsafe {
            if q.stock {
                quantizer_regs_avx2::<O, true>(
                    nsq, dd, x_q10, pulses, s_ltp_q15, delayed_gain_q10, a_q12, b_q14, ar_shp_q13, q, smpl_buf_idx, costs,
                );
            } else {
                quantizer_regs_avx2::<O, false>(
                    nsq, dd, x_q10, pulses, s_ltp_q15, delayed_gain_q10, a_q12, b_q14, ar_shp_q13, q, smpl_buf_idx, costs,
                );
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if q.wrap {
        quantizer_regs_neon::<O, true>(
            nsq, dd, x_q10, pulses, s_ltp_q15, delayed_gain_q10, a_q12, b_q14, ar_shp_q13, q, smpl_buf_idx, costs,
        );
    } else {
        quantizer_regs_neon::<O, false>(
            nsq, dd, x_q10, pulses, s_ltp_q15, delayed_gain_q10, a_q12, b_q14, ar_shp_q13, q, smpl_buf_idx, costs,
        );
    }
    true
}

/// The states' costs as `quantizer_regs` keeps them (all ones past the last state), `None` when the
/// subframe is outside its ranges.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn tagged_costs(dd: &DdLanes, x_q10: &[i32], q: &QuantArgs) -> Option<[u32; 4]> {
    let rd = &dd.rd[..q.n_states];
    let rd_min = rd.iter().fold(i32::MAX, |m, &v| m.min(v)) as i64;
    let rd_max = rd.iter().fold(i32::MIN, |m, &v| m.max(v)) as i64;
    if (cfg!(target_arch = "aarch64") && q.stock)
        || !(0..=i16::MAX as i32).contains(&q.lambda_q10)
        || !(1..=512).contains(&q.offset_q10)
        || rd_max - rd_min > 450_000_000
        || x_q10.iter().any(|x| x.unsigned_abs() >= 1 << 30)
    {
        return None;
    }
    Some(std::array::from_fn(|k| if k < rd.len() { ((rd[k] as i64 - rd_min) as u32) << 2 | k as u32 } else { u32::MAX }))
}

/// The long-term prediction (Q14) of a sample and its difference to the long-term shaping,
/// advancing the two lags.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn long_term(
    nsq: &NsqState,
    s_ltp_q15: &[i32],
    b_q14: &[i16],
    q: &QuantArgs,
    shp_lag: &mut isize,
    pred_lag: &mut isize,
) -> (i32, i32) {
    let ltp_pred_q14 = if q.signal_type == TYPE_VOICED {
        let pl = *pred_lag as usize;
        let mut v = 2;
        for j in 0..LTP_ORDER {
            v = smlawb(v, s_ltp_q15[pl - j], b_q14[j] as i32);
        }
        *pred_lag += 1;
        v.wrapping_shl(1)
    } else {
        0
    };
    let n_ltp_q14 = if q.lag > 0 {
        let s = *shp_lag as usize;
        let mut v = shp_sum(nsq.s_ltp_shp_q14[s], nsq.s_ltp_shp_q14[s - 2], q.harm_packed_q14, q.wrap);
        v = smlawt(v, nsq.s_ltp_shp_q14[s - 1], q.harm_packed_q14);
        *shp_lag += 1;
        ltp_pred_q14.wrapping_sub(v.wrapping_shl(2))
    } else {
        0
    };
    (ltp_pred_q14, n_ltp_q14)
}

/// The scalar end of a sample in `quantizer_regs`: copies the bookkeeping of state `s` to `d` (the
/// same state if none was replaced) and outputs sample `i - delay` from state `winner`. Runs before the
/// sample's own stores, which reuse the oldest slot when the delay is DECISION_DELAY.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn finish_sample(
    nsq: &mut NsqState,
    dd: &mut DdLanes,
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &[i32; DECISION_DELAY],
    q: &QuantArgs,
    i: usize,
    last: usize,
    (d, s, winner): (usize, usize, usize),
) {
    dd.column[d] = dd.column[s];
    dd.seed_init[d] = dd.seed_init[s];
    let delay = q.delay;
    if q.subfr > 0 || i >= delay {
        let c = dd.col(winner, last);
        pulses[q.p_off + i - delay] = round_q10(dd.q_q10[last][c], q.stock) as i8;
        nsq.xq[q.xq_off + i - delay] = xq_out(dd.xq_q14[last][c], delayed_gain_q10[last], 8, q.stock);
        let si = nsq.s_ltp_shp_buf_idx as usize;
        nsq.s_ltp_shp_q14[si - delay] = dd.shape_q14[last][c];
        s_ltp_q15[nsq.s_ltp_buf_idx as usize - delay] = dd.pred_q15[last][c];
    }
    nsq.s_ltp_shp_buf_idx += 1;
    nsq.s_ltp_buf_idx += 1;
}

/// `quantizer_regs` in NEON; `WRAP` is `QuantArgs::wrap`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn quantizer_regs_neon<const O: usize, const WRAP: bool>(
    nsq: &mut NsqState,
    dd: &mut DdLanes,
    x_q10: &[i32],
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    q: &QuantArgs,
    smpl_buf_idx: &mut usize,
    costs: [u32; 4],
) {
    use std::arch::aarch64::*;
    let n_states = q.n_states;
    let predict_order = q.predict_order;
    let delay = q.delay;
    let mut shp_lag = nsq.s_ltp_shp_buf_idx as isize - q.lag as isize + 1;
    let mut pred_lag = nsq.s_ltp_buf_idx as isize - q.lag as isize + 2;
    let gain_q10 = q.gain_q16 >> 6;
    // `a[j] << 15`, the SQDMULH multiplier of tap j (zero past the order: no contribution)
    let lpc_cv: [i32; NSQ_LPC_BUF_LENGTH] =
        std::array::from_fn(|j| if j < predict_order { (a_q12[j] as i32) << 15 } else { 0 });
    // `(c as i16) << 15`: the SQDMULH multipliers of the shaping taps
    let ar: [i32; O] = std::array::from_fn(|k| (ar_shp_q13[k] as i32) << 15);
    const ID: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // byte k of lane j to 4 k + j, and back for one lane into all
    const BY_BYTE: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
    const IN_LANE: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
    // SAFETY: NEON is baseline on aarch64; every pointer is a row of `dd` or a local array of 4 lanes.
    unsafe {
        let set = |x: i32| vdupq_n_s32(x);
        let s32 = |v: uint32x4_t| vreinterpretq_s32_u32(v);
        let u32v = |v: int32x4_t| vreinterpretq_u32_s32(v);
        let sub = |a: int32x4_t, b: int32x4_t| if WRAP { vsubq_s32(a, b) } else { vqsubq_s32(a, b) };
        let bytes = |v: uint32x4_t| vreinterpretq_u8_u32(v);
        let perm = |v: int32x4_t, t: uint8x16_t| vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(v), t));
        let perm2 = |a: int32x4_t, b: int32x4_t, t: uint8x16_t| {
            vreinterpretq_s32_u8(vqtbl2q_u8(uint8x16x2_t(vreinterpretq_u8_s32(a), vreinterpretq_u8_s32(b)), t))
        };
        // `BSL`, out of the compiler's sight: it takes selects with constants apart into two
        // dependent operations.
        let sel = |m: uint32x4_t, a: int32x4_t, b: int32x4_t| {
            let mut v = s32(m);
            std::arch::asm!("bsl {0:v}.16b, {1:v}.16b, {2:v}.16b", inout(vreg) v, in(vreg) a, in(vreg) b,
                options(pure, nomem, nostack, preserves_flags));
            v
        };
        // An empty `asm!` the compiler cannot see through: it keeps a partial sum as it is, so that
        // the newest term, last to arrive, is not added first.
        let keep = |mut v: int32x4_t| {
            std::arch::asm!("/* {0:v} */", inout(vreg) v, options(pure, nomem, nostack, preserves_flags));
            v
        };
        let c15 = |c: i32| vdupq_n_s32(((c as i16) as i32) << 15);
        let min4 = |v: uint32x4_t| {
            let p = vpminq_u32(v, v);
            vpminq_u32(p, p)
        };
        let max4 = |v: uint32x4_t| {
            let p = vpmaxq_u32(v, v);
            vpmaxq_u32(p, p)
        };
        // constants
        let id = vld1q_u8(ID.as_ptr());
        let by_byte = vld1q_u8(BY_BYTE.as_ptr());
        let byte_of = vld1q_u8(IN_LANE.as_ptr());
        let first_byte = vdupq_n_u8(0);
        let low2 = vdupq_n_u8(3);
        let lane_tag = vld1q_u32([0, 1, 2, 3].as_ptr());
        let valid = vld1q_u32(VALID_LANES[n_states & 1].as_ptr());
        let penalty = vandq_u32(vdupq_n_u32(((i32::MAX >> 4) as u32) << 2), valid);
        let wv = c15(q.warping_q16);
        let (tilt, lf_lo, lf_hi) = (c15(q.tilt_q14), c15(q.lf_shp_q14), set((q.lf_shp_q14 >> 16) << 15));
        let off = set(q.offset_q10);
        let lam = set(q.lambda_q10);
        let rdo = vdupq_n_u32(if q.lambda_q10 > 2048 { (q.lambda_q10 / 2 - 512) as u32 } else { 0 });
        let q_lo = set(-(31 << 10) - q.offset_q10);
        let q_hi = set((30 << 10) - q.offset_q10);
        let adjust = set(QUANT_LEVEL_ADJUST_Q10);
        let step = set(1024 - QUANT_LEVEL_ADJUST_Q10);
        let step_rate = set((1024 - QUANT_LEVEL_ADJUST_Q10) * q.lambda_q10);
        // state
        let mut rows: [int32x4_t; O] = std::array::from_fn(|k| vld1q_s32(dd.s_ar2[k].as_ptr()));
        let mut cost = vld1q_u32(costs.as_ptr());
        let mut seed = vld1q_s32(dd.seed.as_ptr());
        let mut diff = vld1q_s32(dd.diff.as_ptr());
        let mut lf_ar = vld1q_s32(dd.lf_ar.as_ptr());
        let mut shape = vld1q_s32(dd.shape_q14[*smpl_buf_idx].as_ptr());
        // the last sample's survivor permutation, pending on the s_lpc rows (none at the start)
        let mut one = id;
        let mut slot = *smpl_buf_idx;
        // 5 taps take about as long as the choice (Neoverse-N2: speech 1.5 to 1.9 % faster than none)
        const FIRST: usize = 5;
        let first_taps = |a: int32x4_t, b: int32x4_t, rows: &[int32x4_t; O]| {
            let w0 = vqdmulhq_s32(rows[0], wv);
            let mut p = (vaddq_s32(a, w0), vaddq_s32(b, w0));
            let mut out = [p; FIRST];
            let mut k = 1;
            while k < FIRST {
                let (s, old) = (rows[k], rows[k - 1]);
                let tap = |t: int32x4_t| vaddq_s32(old, vqdmulhq_s32(vsubq_s32(s, t), wv));
                p = (tap(p.0), tap(p.1));
                out[k] = p;
                k += 1;
            }
            out
        };
        let mut ahead = first_taps(diff, diff, &rows).map(|(a, _)| a);
        for (i, &xq10) in x_q10.iter().enumerate() {
            let (ltp_pred_q14, n_ltp_q14) = long_term(nsq, s_ltp_q15, b_q14, q, &mut shp_lag, &mut pred_lag);
            // Short prediction over rows i..=i+15 (row i+15-j against a[j]), applying the last
            // sample's survivor permutation to rows i..i+15 on the way (written back; row i+15 is
            // the newest, already in its final lanes): no separate copy and no branch.
            let rows_lpc = dd.s_lpc[i..i + NSQ_LPC_BUF_LENGTH].as_mut_ptr() as *mut i32;
            let mut lpc = set((predict_order >> 1) as i32);
            // The warped shaping filter (`x4::warped_ar`): one serial chain through all taps. The
            // prediction's rows go in between, so that the core finds them while it waits for the chain.
            let mut n_ar = set((O >> 1) as i32);
            // The first `FIRST` taps ran for both candidates of every state while the last sample's
            // choice was still being made; here each state only picks its own.
            let mut old = perm(rows[FIRST - 1], one);
            let mut t = ahead[FIRST - 1];
            macro_rules! taps {
                ($($k:literal)*) => { $(
                    if $k < O {
                        if $k < FIRST {
                            t = ahead[$k];
                        } else {
                            let s = perm(rows[$k], one);
                            t = vaddq_s32(old, vqdmulhq_s32(vsubq_s32(s, t), wv));
                            old = s;
                        }
                        rows[$k] = t;
                        n_ar = vaddq_s32(keep(n_ar), vqdmulhq_n_s32(t, ar[$k]));
                    }
                    if $k < NSQ_LPC_BUF_LENGTH {
                        let p = rows_lpc.add(4 * $k);
                        let mut v = vld1q_s32(p);
                        if $k < NSQ_LPC_BUF_LENGTH - 1 {
                            v = perm(v, one);
                            vst1q_s32(p, v);
                        }
                        lpc = vaddq_s32(lpc, vqdmulhq_n_s32(v, lpc_cv[NSQ_LPC_BUF_LENGTH - 1 - $k]));
                    }
                )* };
            }
            const { assert!(O <= 24 && NSQ_LPC_BUF_LENGTH <= 24) };
            taps!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23);
            let _ = old;
            let lpc = vshlq_n_s32::<4>(lpc);

            // --- the residual, sign-flipped by the dither: `cond_neg(x - round(d / 16)) - offset`
            seed = vmlaq_s32(set(907633515), seed, set(196314165));
            let neg = vshrq_n_s32::<31>(seed);
            let n_ar = vaddq_s32(vshlq_n_s32::<3>(n_ar), vshlq_n_s32::<2>(vqdmulhq_s32(lf_ar, tilt)));
            let n_lf = vshlq_n_s32::<2>(vaddq_s32(vqdmulhq_s32(shape, lf_lo), vqdmulhq_s32(lf_ar, lf_hi)));
            let feedback = if WRAP { vaddq_s32(n_ar, n_lf) } else { vqaddq_s32(n_ar, n_lf) };
            let d = sub(vaddq_s32(set(n_ltp_q14), lpc), feedback);
            let xs = vsubq_s32(vsubq_s32(veorq_s32(set(xq10), neg), neg), off);
            // `x - round(d / 16) == x + round(!d / 16)` with halves rounded up
            let qr = vrsraq_n_s32::<4>(xs, veorq_s32(d, s32(vcgeq_s32(seed, set(0)))));
            // --- the two levels around it, on sign and magnitude
            let sgn = vshrq_n_s32::<31>(qr);
            let qc = vminq_s32(vmaxq_s32(qr, q_lo), q_hi);
            let mag = veorq_s32(qc, sgn);
            let v = vqsubq_u32(u32v(mag), rdo);
            let inner = s32(vandq_u32(v, vdupq_n_u32(!1023)));
            let nz = vcgtq_u32(v, vdupq_n_u32(1023));
            let adj = vandq_s32(s32(nz), adjust);
            let h = vsubq_s32(vsubq_s32(mag, sgn), inner);
            let e_in = vaddq_s32(h, adj);
            let e_out = vsubq_s32(h, step);
            let soff = vsubq_s32(veorq_s32(off, sgn), sgn);
            let r = vaddq_s32(inner, soff);
            // the inner level 0 costs `offset * lambda` for both signs
            let r_in = vaddq_s32(inner, sel(nz, vsubq_s32(soff, adjust), off));
            let rd_in = vmlaq_s32(vmulq_s32(e_in, e_in), r_in, lam);
            let rd_out = vaddq_s32(vmlaq_s32(vmulq_s32(e_out, e_out), r, lam), step_rate);
            let scale = |v: int32x4_t| vandq_u32(vshrq_n_u32::<8>(u32v(v)), vdupq_n_u32(!3)); // (v >> 10) << 2
            let (rd_in, rd_out) = (scale(rd_in), scale(rd_out));
            // equal costs: the higher of the two levels wins (libopus's `rd1 < rd2 ? q1 : q2`)
            let in_first = vcgtq_u32(vsubq_u32(rd_out, u32v(sgn)), rd_in);
            let offs = vsubq_s32(off, sgn);
            let q_in = vaddq_s32(veorq_s32(vsubq_s32(inner, adj), sgn), offs);
            let q_out = vaddq_s32(veorq_s32(vaddq_s32(inner, step), sgn), offs);
            let base = vsubq_s32(vaddq_s32(lpc, set(ltp_pred_q14.wrapping_sub(xq10.wrapping_shl(4)))), neg);
            let diff_of = |q: int32x4_t| vaddq_s32(base, veorq_s32(vshlq_n_s32::<4>(q), neg));
            let (d_in, d_out) = (diff_of(q_in), diff_of(q_out));
            let (d_first, d_second) = (vbslq_s32(in_first, d_in, d_out), vbslq_s32(in_first, d_out, d_in));
            let both = first_taps(d_first, d_second, &rows);
            let cost0 = vqaddq_u32(cost, vminq_u32(rd_in, rd_out));
            let cost1 = vqaddq_u32(cost, vmaxq_u32(rd_in, rd_out));

            // --- the survivors
            slot = if slot == 0 { DECISION_DELAY - 1 } else { slot - 1 };
            let last = if slot + delay >= DECISION_DELAY { slot + delay - DECISION_DELAY } else { slot + delay };
            // each state's random state in the oldest slot (independent of this sample's values)
            let rand: [i32; 4] = std::array::from_fn(|k| dd.rand_state[last][dd.col(k, last)]);
            let rand = vreinterpretq_u32_s32(vld1q_s32(rand.as_ptr()));
            // winner: the lowest cost; a penalty for the states with another random state
            let win = min4(cost0);
            let win_bytes = vsliq_n_u8::<2>(vqtbl1q_u8(bytes(win), first_byte), byte_of);
            let win_rand = vreinterpretq_u32_u8(vqtbl1q_u8(vqtbl1q_u8(bytes(rand), by_byte), win_bytes));
            let pen = vbicq_u32(penalty, vceqq_u32(rand, win_rand));
            // the worst state (highest cost, on ties the first lane) ...
            let high = vaddq_u32(vandq_u32(veorq_u32(cost0, vdupq_n_u32(3)), valid), pen);
            let worst = max4(high);
            // ... continues as the best second candidate where that is cheaper
            let cost1 = vaddq_u32(cost1, pen);
            let best = min4(cost1);
            let replaced = vandq_u32(vceqq_u32(high, worst), vcgtq_u32(worst, vorrq_u32(best, vdupq_n_u32(3))));
            let from = vsliq_n_u8::<2>(byte_of, vandq_u8(vqtbl1q_u8(bytes(best), first_byte), low2));
            one = bytes(u32v(sel(replaced, vreinterpretq_s32_u8(from), vreinterpretq_s32_u8(id))));
            // the same with the replaced lane from a second register
            let from2 = vorrq_u8(from, vdupq_n_u8(16));
            let two = bytes(u32v(sel(replaced, vreinterpretq_s32_u8(from2), vreinterpretq_s32_u8(id))));

            // --- every state's next values
            let pick = |a: int32x4_t, b: int32x4_t| perm2(vbslq_s32(in_first, a, b), vbslq_s32(in_first, b, a), two);
            let take = |a: int32x4_t, b: int32x4_t| sel(replaced, perm(b, from), a);
            diff = take(d_first, d_second);
            ahead = both.map(|(a, b)| take(a, b));
            let level = pick(q_in, q_out);
            // the replaced lane takes its own tag back
            let c = perm2(s32(vaddq_u32(cost0, pen)), s32(cost1), two);
            cost = vbslq_u32(vdupq_n_u32(3), lane_tag, u32v(c));
            let xq = vaddq_s32(diff, set(xq10.wrapping_shl(4)));
            lf_ar = vsubq_s32(diff, perm(n_ar, one));
            shape = sub(lf_ar, perm(n_lf, one));
            let exc = vsubq_s32(xq, perm(lpc, one));
            seed = vrsraq_n_s32::<10>(perm(seed, one), level);

            // --- bookkeeping
            let (best, worst) = (vgetq_lane_u32::<0>(best), vgetq_lane_u32::<0>(worst));
            let s = (best & 3) as usize;
            let d = if worst > best | 3 { (!worst & 3) as usize } else { s };
            let winner = (vgetq_lane_u32::<0>(win) & 3) as usize;
            finish_sample(nsq, dd, pulses, s_ltp_q15, delayed_gain_q10, q, i, last, (d, s, winner));
            vst1q_s32(dd.s_lpc[NSQ_LPC_BUF_LENGTH + i].as_mut_ptr(), xq);
            vst1q_s32(dd.xq_q14[slot].as_mut_ptr(), xq);
            vst1q_s32(dd.q_q10[slot].as_mut_ptr(), level);
            vst1q_s32(dd.pred_q15[slot].as_mut_ptr(), vaddq_s32(exc, exc));
            vst1q_s32(dd.shape_q14[slot].as_mut_ptr(), shape);
            vst1q_s32(dd.rand_state[slot].as_mut_ptr(), seed);
            for k in 0..4 {
                dd.column[k][slot] = k as u8;
            }
            delayed_gain_q10[slot] = gain_q10;
        }
        *smpl_buf_idx = slot;
        for (k, row) in rows.iter().enumerate() {
            vst1q_s32(dd.s_ar2[k].as_mut_ptr(), perm(*row, one));
        }
        vst1q_s32(dd.seed.as_mut_ptr(), seed);
        vst1q_s32(dd.diff.as_mut_ptr(), diff);
        vst1q_s32(dd.lf_ar.as_mut_ptr(), lf_ar);
        vst1q_s32(dd.rd.as_mut_ptr(), s32(vshrq_n_u32::<2>(cost)));
        // the last sample's pending permutation on its rows len-1..len+15 (the newest is final)
        for row in &mut dd.s_lpc[q.length - 1..q.length + NSQ_LPC_BUF_LENGTH - 1] {
            vst1q_s32(row.as_mut_ptr(), perm(vld1q_s32(row.as_ptr()), one));
        }
    }
    let len = q.length;
    dd.s_lpc.copy_within(len..len + NSQ_LPC_BUF_LENGTH, 0);
}

/// `quantizer_regs` in AVX2; `STOCK` has the roundings of libopus's `NSQ_del_dec_avx2` (`QuantArgs`).
///
/// The filter and prediction rows are kept in 64-bit lanes with the value in the low half, the form
/// `_mm256_mul_epi32` takes; the high halves are not used. A survivor copy is one `vpermd` per row,
/// indexed by twice the source lane, or `vpermilps` for 32-bit lanes; both ignore the upper bits of the
/// index, so a cost serves as one: its low two bits are its lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// `taps!` indexes with literals behind `if $k < ..`: the branches out of bounds are never taken
#[allow(clippy::too_many_arguments, clippy::out_of_bounds_indexing)]
#[inline(never)]
unsafe fn quantizer_regs_avx2<const O: usize, const STOCK: bool>(
    nsq: &mut NsqState,
    dd: &mut DdLanes,
    x_q10: &[i32],
    pulses: &mut [i8],
    s_ltp_q15: &mut [i32],
    delayed_gain_q10: &mut [i32; DECISION_DELAY],
    a_q12: &[i16],
    b_q14: &[i16],
    ar_shp_q13: &[i16],
    q: &QuantArgs,
    smpl_buf_idx: &mut usize,
    costs: [u32; 4],
) {
    use std::arch::x86_64::*;
    let delay = q.delay;
    let mut shp_lag = nsq.s_ltp_shp_buf_idx as isize - q.lag as isize + 1;
    let mut pred_lag = nsq.s_ltp_buf_idx as isize - q.lag as isize + 2;
    let gain_q10 = q.gain_q16 >> 6;
    // multipliers (`c << 16` per 64-bit lane); the prediction's in row order, zero past its order
    let mut lpc_cv = [_mm256_setzero_si256(); NSQ_LPC_BUF_LENGTH];
    for (j, &a) in a_q12[..q.predict_order].iter().enumerate() {
        lpc_cv[NSQ_LPC_BUF_LENGTH - 1 - j] = _mm256_set1_epi32((a as i32) << 16);
    }
    let ar: [__m256i; O] = {
        let mut v = [_mm256_setzero_si256(); O];
        for (v, &a) in v.iter_mut().zip(ar_shp_q13) {
            *v = _mm256_set1_epi32((a as i32) << 16);
        }
        v
    };
    let set = |x: i32| _mm_set1_epi32(x);
    let load = |v: &[i32; 4]| _mm_loadu_si128(v.as_ptr() as *const __m128i);
    let store = |v: &mut [i32; 4], x: __m128i| _mm_storeu_si128(v.as_mut_ptr() as *mut __m128i, x);
    let widen = |v: __m128i| _mm256_cvtepi32_epi64(v);
    let low = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    let high = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
    let narrow = |v: __m256i, half: __m256i| _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v, half));
    let perm = |v: __m128i, from: __m128i| _mm_castps_si128(_mm_permutevar_ps(_mm_castsi128_ps(v), from));
    let perm_wide = |v: __m256i, from: __m256i| _mm256_permutevar8x32_epi32(v, from);
    let wide_index = |from: __m128i| {
        let v = _mm256_cvtepu32_epi64(from);
        _mm256_add_epi32(v, v)
    };
    let sel = |m: __m128i, a: __m128i, b: __m128i| _mm_blendv_epi8(b, a, m);
    let cond_neg = |v: __m128i, m: __m128i| _mm_sub_epi32(_mm_xor_si128(v, m), m);
    let min4 = |v: __m128i| {
        let p = _mm_min_epu32(v, _mm_shuffle_epi32::<0b10_11_00_01>(v));
        _mm_min_epu32(p, _mm_shuffle_epi32::<0b01_00_11_10>(p))
    };
    let max4 = |v: __m128i| {
        let p = _mm_max_epu32(v, _mm_shuffle_epi32::<0b10_11_00_01>(v));
        _mm_max_epu32(p, _mm_shuffle_epi32::<0b01_00_11_10>(p))
    };
    // `_mm256_mul_epi32`, out of the compiler's sight: LLVM moves the sign extension of a constant
    // factor out of the loop, then no longer finds `vpmuldq` in the 64-bit product that is left and
    // emulates it (12 instructions).
    let mul = |a: __m256i, b: __m256i| {
        let v: __m256i;
        std::arch::asm!("vpmuldq {0}, {1}, {2}", lateout(ymm_reg) v, in(ymm_reg) a, in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags));
        v
    };
    // An empty `asm!`: it keeps a partial sum as it is, so that the newest term, last to arrive, is
    // not added first.
    let keep = |mut v: __m256i| {
        std::arch::asm!("/* {0} */", inout(ymm_reg) v, options(pure, nomem, nostack, preserves_flags));
        v
    };
    // constants
    let lane_tag = _mm_setr_epi32(0, 1, 2, 3);
    let three = set(3);
    let v = &VALID_LANES[q.n_states & 1];
    let valid = _mm_loadu_si128(v.as_ptr() as *const __m128i);
    let invalid = _mm_xor_si128(valid, set(-1));
    let penalty = _mm_and_si128(set((i32::MAX >> 4) << 2), valid);
    let wv = _mm256_set1_epi32(((q.warping_q16 as i16) as i32) << 16);
    let c16 = |c: i32| set(((c as i16) as i32) << 16);
    let (tilt, lf_lo, lf_hi) = (c16(q.tilt_q14), c16(q.lf_shp_q14), set(q.lf_shp_q14 & !0xffff));
    let off = set(q.offset_q10);
    let lam = set(q.lambda_q10);
    let rdo = set(if q.lambda_q10 > 2048 { q.lambda_q10 / 2 - 512 } else { 0 });
    let q_lo = set(-(31 << 10) - q.offset_q10);
    let q_hi = set((30 << 10) - q.offset_q10);
    let adjust = set(QUANT_LEVEL_ADJUST_Q10);
    let step = set(1024 - QUANT_LEVEL_ADJUST_Q10);
    let step_rate = set((1024 - QUANT_LEVEL_ADJUST_Q10) * q.lambda_q10);
    // state
    let mut rows = [_mm256_setzero_si256(); O];
    for (row, v) in rows.iter_mut().zip(&dd.s_ar2) {
        *row = widen(load(v));
    }
    let mut s_lpc = [_mm256_setzero_si256(); MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH];
    for (row, v) in s_lpc[..NSQ_LPC_BUF_LENGTH].iter_mut().zip(&dd.s_lpc) {
        *row = widen(load(v));
    }
    let mut cost = _mm_loadu_si128(costs.as_ptr() as *const __m128i);
    let mut seed = load(&dd.seed);
    let mut diff = load(&dd.diff);
    let mut lf_ar = load(&dd.lf_ar);
    let mut shape = load(&dd.shape_q14[*smpl_buf_idx]);
    // the last sample's survivor permutation, pending on the filter and prediction rows
    let mut one = wide_index(lane_tag);
    let mut slot = *smpl_buf_idx;
    // 3 to 6 taps measure the same here
    const FIRST: usize = 5;
    // `old + (((s - t) * w) >> 16)`
    let tap = |old: __m256i, s: __m256i, t: __m256i| {
        _mm256_add_epi32(old, _mm256_srli_epi64::<32>(mul(_mm256_sub_epi32(s, t), wv)))
    };
    let first_taps = |a: __m256i, b: __m256i, rows: &[__m256i; O]| {
        let w0 = _mm256_srli_epi64::<32>(mul(rows[0], wv));
        let mut p = (_mm256_add_epi32(a, w0), _mm256_add_epi32(b, w0));
        let mut out = [p; FIRST];
        for k in 1..FIRST {
            p = (tap(rows[k - 1], rows[k], p.0), tap(rows[k - 1], rows[k], p.1));
            out[k] = p;
        }
        out
    };
    let mut ahead = {
        let d = widen(diff);
        first_taps(d, d, &rows).map(|(a, _)| a)
    };
    for (i, &xq10) in x_q10.iter().enumerate() {
        let (ltp_pred_q14, n_ltp_q14) = long_term(nsq, s_ltp_q15, b_q14, q, &mut shp_lag, &mut pred_lag);
        // Short prediction and warped shaping filter, interleaved as in `quantizer_regs_neon`; the
        // sums are in the high halves of the 64-bit lanes.
        let lpc_rows: &mut [__m256i; NSQ_LPC_BUF_LENGTH] =
            (&mut s_lpc[i..i + NSQ_LPC_BUF_LENGTH]).try_into().unwrap();
        let mut lpc = _mm256_set1_epi64x(((q.predict_order >> 1) as i64) << 32);
        let mut n_ar = _mm256_set1_epi64x(((O >> 1) as i64) << 32);
        let mut old = perm_wide(rows[FIRST - 1], one);
        let mut t = ahead[FIRST - 1];
        macro_rules! taps {
            ($($k:literal)*) => { $(
                if $k < O {
                    if $k < FIRST {
                        t = ahead[$k];
                    } else {
                        let s = perm_wide(rows[$k], one);
                        t = tap(old, s, t);
                        old = s;
                    }
                    rows[$k] = t;
                    n_ar = _mm256_add_epi32(keep(n_ar), mul(t, ar[$k]));
                }
                if $k < NSQ_LPC_BUF_LENGTH {
                    let mut v = lpc_rows[$k];
                    // the newest row is already in its final lanes
                    if $k < NSQ_LPC_BUF_LENGTH - 1 {
                        v = perm_wide(v, one);
                        lpc_rows[$k] = v;
                    }
                    lpc = _mm256_add_epi32(lpc, mul(v, lpc_cv[$k]));
                }
            )* };
        }
        const { assert!(O <= 24 && NSQ_LPC_BUF_LENGTH <= 24) };
        taps!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23);
        let _ = old;
        let lpc = _mm_slli_epi32::<4>(narrow(lpc, high));

        // --- the residual, sign-flipped by the dither: `cond_neg(x - round(d / 16)) - offset`
        seed = _mm_add_epi32(set(907633515), _mm_mullo_epi32(seed, set(196314165)));
        let neg = _mm_srai_epi32::<31>(seed);
        let n_ar = _mm_add_epi32(
            _mm_slli_epi32::<3>(narrow(n_ar, high)),
            _mm_slli_epi32::<2>(x4::smulwb4(lf_ar, tilt)),
        );
        let n_lf = _mm_slli_epi32::<2>(_mm_add_epi32(x4::smulwb4(shape, lf_lo), x4::smulwb4(lf_ar, lf_hi)));
        let d = x4::sat_sub4(_mm_add_epi32(set(n_ltp_q14), lpc), x4::sat_add4(n_ar, n_lf));
        let rounded = if STOCK {
            _mm_srai_epi32::<4>(_mm_add_epi32(d, set(8)))
        } else {
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_srai_epi32::<3>(d), set(1)))
        };
        let xs = _mm_sub_epi32(cond_neg(set(xq10), neg), off);
        let qr = _mm_sub_epi32(xs, cond_neg(rounded, neg));
        // --- the two levels around it, on sign and magnitude
        let sgn = _mm_srai_epi32::<31>(qr);
        let mag = _mm_xor_si128(_mm_min_epi32(_mm_max_epi32(qr, q_lo), q_hi), sgn);
        let v = _mm_sub_epi32(_mm_max_epu32(mag, rdo), rdo);
        let inner = _mm_and_si128(v, set(!1023));
        let nz = _mm_cmpgt_epi32(v, set(1023));
        let adj = _mm_and_si128(nz, adjust);
        let h = _mm_sub_epi32(_mm_sub_epi32(mag, sgn), inner);
        let soff = cond_neg(off, sgn);
        // the inner level 0 costs `offset * lambda` for both signs
        let r_in = _mm_add_epi32(inner, sel(nz, _mm_sub_epi32(soff, adjust), off));
        let r_out = _mm_add_epi32(inner, soff);
        // every factor fits 16 bits, and the second one of each product has a zero high half
        let sq = |e: __m128i| {
            let e = _mm_abs_epi32(e);
            _mm_madd_epi16(e, e)
        };
        let scale = |v: __m128i| _mm_and_si128(_mm_srli_epi32::<8>(v), set(!3)); // (v >> 10) << 2
        let rd_in = scale(_mm_add_epi32(sq(_mm_add_epi32(h, adj)), _mm_madd_epi16(r_in, lam)));
        let rd_out = scale(_mm_add_epi32(
            _mm_add_epi32(sq(_mm_sub_epi32(h, step)), step_rate),
            _mm_madd_epi16(r_out, lam),
        ));
        // equal costs: the higher of the two levels wins (libopus's `rd1 < rd2 ? q1 : q2`)
        let in_first = _mm_cmpgt_epi32(_mm_sub_epi32(rd_out, sgn), rd_in);
        let offs = _mm_sub_epi32(off, sgn);
        let q_in = _mm_add_epi32(_mm_xor_si128(_mm_sub_epi32(inner, adj), sgn), offs);
        let q_out = _mm_add_epi32(_mm_xor_si128(_mm_add_epi32(inner, step), sgn), offs);
        let (q_first, q_second) = (sel(in_first, q_in, q_out), sel(in_first, q_out, q_in));
        let base = _mm_sub_epi32(_mm_add_epi32(lpc, set(ltp_pred_q14.wrapping_sub(xq10.wrapping_shl(4)))), neg);
        let diff_of = |q: __m128i| _mm_add_epi32(base, _mm_xor_si128(_mm_slli_epi32::<4>(q), neg));
        let (d_first, d_second) = (diff_of(q_first), diff_of(q_second));
        let both = first_taps(widen(d_first), widen(d_second), &rows);
        let cost0 = _mm_or_si128(_mm_add_epi32(cost, _mm_min_epi32(rd_in, rd_out)), invalid);
        let cost1 = _mm_or_si128(_mm_add_epi32(cost, _mm_max_epi32(rd_in, rd_out)), invalid);

        // --- the survivors
        slot = if slot == 0 { DECISION_DELAY - 1 } else { slot - 1 };
        let last = if slot + delay >= DECISION_DELAY { slot + delay - DECISION_DELAY } else { slot + delay };
        // each state's random state in the oldest slot (independent of this sample's values)
        let rand_of = |k: usize| dd.rand_state[last][dd.col(k, last)];
        let rand = _mm_setr_epi32(rand_of(0), rand_of(1), rand_of(2), rand_of(3));
        // winner: the lowest cost; a penalty for the states with another random state
        let win = min4(cost0);
        let pen = _mm_andnot_si128(_mm_cmpeq_epi32(rand, perm(rand, win)), penalty);
        // the worst state (highest cost, on ties the first lane) ...
        let worst_of = _mm_add_epi32(_mm_and_si128(_mm_xor_si128(cost0, three), valid), pen);
        let worst = max4(worst_of);
        // ... continues as the best second candidate where that is cheaper
        let cost1 = _mm_add_epi32(cost1, pen);
        let best = min4(cost1);
        let best_top = _mm_or_si128(best, three);
        let not_cheaper = _mm_cmpeq_epi32(_mm_max_epu32(worst, best_top), best_top);
        let replaced = _mm_andnot_si128(not_cheaper, _mm_cmpeq_epi32(worst_of, worst));
        let from = sel(replaced, best, lane_tag);
        one = wide_index(from);

        // --- every state's next values
        let replaced_wide = widen(replaced);
        ahead = both.map(|(a, b)| _mm256_blendv_epi8(a, perm_wide(b, one), replaced_wide));
        let pick = |a: __m128i, b: __m128i| sel(replaced, perm(b, best), a);
        diff = pick(d_first, d_second);
        let level = pick(q_first, q_second);
        // the replaced lane takes its own tag back
        let c = pick(_mm_add_epi32(cost0, pen), cost1);
        cost = _mm_or_si128(_mm_andnot_si128(three, c), lane_tag);
        let xq = _mm_add_epi32(diff, set(xq10.wrapping_shl(4)));
        lf_ar = _mm_sub_epi32(diff, perm(n_ar, from));
        shape = x4::sat_sub4(lf_ar, perm(n_lf, from));
        let exc = _mm_sub_epi32(xq, perm(lpc, from));
        // levels are far from overflow: one rounding for both modes
        seed = _mm_add_epi32(perm(seed, from), _mm_srai_epi32::<10>(_mm_add_epi32(level, set(512))));

        // --- bookkeeping
        let gpr = |v: __m128i| _mm_cvtsi128_si32(v) as u32;
        let (best, worst) = (gpr(best), gpr(worst));
        let s = (best & 3) as usize;
        let d = if worst > best | 3 { (!worst & 3) as usize } else { s };
        finish_sample(nsq, dd, pulses, s_ltp_q15, delayed_gain_q10, q, i, last, (d, s, (gpr(win) & 3) as usize));
        s_lpc[NSQ_LPC_BUF_LENGTH + i] = widen(xq);
        store(&mut dd.xq_q14[slot], xq);
        store(&mut dd.q_q10[slot], level);
        store(&mut dd.pred_q15[slot], _mm_add_epi32(exc, exc));
        store(&mut dd.shape_q14[slot], shape);
        store(&mut dd.rand_state[slot], seed);
        for k in 0..4 {
            dd.column[k][slot] = k as u8;
        }
        delayed_gain_q10[slot] = gain_q10;
    }
    *smpl_buf_idx = slot;
    for (v, row) in dd.s_ar2.iter_mut().zip(&rows) {
        store(v, narrow(perm_wide(*row, one), low));
    }
    store(&mut dd.seed, seed);
    store(&mut dd.diff, diff);
    store(&mut dd.lf_ar, lf_ar);
    store(&mut dd.rd, _mm_srli_epi32::<2>(cost));
    // the last sample's permutation is pending on all rows but the newest
    let len = q.length;
    for (k, row) in s_lpc[len..len + NSQ_LPC_BUF_LENGTH].iter().enumerate() {
        let row = if k < NSQ_LPC_BUF_LENGTH - 1 { perm_wide(*row, one) } else { *row };
        store(&mut dd.s_lpc[len + k], narrow(row, low));
    }
    dd.s_lpc.copy_within(len..len + NSQ_LPC_BUF_LENGTH, 0);
}


/// Lane kernels for `quantizer_lanes`: four `silk_SMLAWB` at once as in libopus
/// `NSQ_del_dec_avx2.c`. `_mm256_mul_epi32(b, c << 16)` gives `b * c * 2^16` in
/// a 64-bit lane whose high dword is `(b * c) >> 16` exactly (`floor`, as the
/// scalar `>> 16`); 32-bit adds on those dwords are the scalar wrapping adds.
/// On aarch64 the NEON versions use `SQDMULH` against `c << 15` (see `smulw4`) for the same
/// products. Without either, the same functions run the scalar formulas lane by lane.
mod x4 {
    use crate::silk::fixed::smlawb;

    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64::*;

    /// `(b * c) >> 16` per lane with `c` a 16-bit value (`silk_SMULWB` with `c = c as i16`), exact:
    /// `SQDMULH` returns the high half of `2 * b * (c << 15)`, which is `floor(b * c / 2^16)`, and
    /// cannot saturate since `|c << 15| <= 2^30` (it saturates only for `i32::MIN * i32::MIN`).
    /// `c15` is `(c as i16 as i32) << 15` (or `(c >> 16) << 15` for `SMLAWT`'s top half).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn smulw4(b: int32x4_t, c15: int32x4_t) -> int32x4_t {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { vqdmulhq_s32(b, c15) }
    }

    /// `(c as i16 as i32) << 15`, the multiplier `smulw4` wants.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn c15(c: i32) -> int32x4_t {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { vdupq_n_s32(((c as i16) as i32) << 15) }
    }

    /// `short_prediction` for 4 states: `rows[k]` is `s_lpc[base - order + 1 + k]`.
    #[inline(always)]
    /// `(c as i32) << 16` broadcast over 8 lanes, per coefficient (rest zero): the multiplier form
    /// `_mm256_mul_epi32` wants, built once per subframe.
    pub(super) fn coef_vectors<const N: usize>(c: &[i16]) -> [[i32; 8]; N] {
        let mut out = [[0i32; 8]; N];
        for (o, &v) in out.iter_mut().zip(c) {
            // aarch64: the `SQDMULH` multiplier of `smulw4` (`c << 15`), loaded as a scalar per tap
            #[cfg(target_arch = "aarch64")]
            let sh = 15;
            #[cfg(not(target_arch = "aarch64"))]
            let sh = 16;
            *o = [(v as i32) << sh; 8];
        }
        out
    }

    pub(super) fn short_prediction(rows: &[[i32; 4]], coef: &[i16], cv: &[[i32; 8]], order: usize) -> [i32; 4] {
        debug_assert!(rows.len() == order && coef.len() >= order);
        #[cfg(target_arch = "aarch64")]
        let _ = coef;
        #[cfg(target_arch = "x86_64")]
        if super::lanes_available() {
            // SAFETY: AVX2 detected; rows/coef bounds as asserted.
            return unsafe { short_prediction_avx2(rows, cv, order) };
        }
        #[cfg(target_arch = "aarch64")]
        if super::lanes_available() {
            return short_prediction_neon(rows, cv, order);
        }
        let mut out = [(order >> 1) as i32; 4];
        for j in 0..order {
            let row = rows[order - 1 - j];
            for l in 0..4 {
                out[l] = smlawb(out[l], row[l], coef[j] as i32);
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn short_prediction_avx2(rows: &[[i32; 4]], cv: &[[i32; 8]], order: usize) -> [i32; 4] {
        let mut acc = _mm256_set1_epi64x(((order >> 1) as i64) << 32);
        let top = rows.as_ptr().add(order - 1);
        for j in 0..order {
            let v = _mm256_cvtepi32_epi64(_mm_loadu_si128(top.sub(j) as *const __m128i));
            let c = _mm256_loadu_si256(cv.as_ptr().add(j) as *const __m256i);
            acc = _mm256_add_epi32(acc, _mm256_mul_epi32(v, c));
        }
        high_dwords(acc)
    }

    /// Four independent 2-tap accumulators would reorder wrapping adds, which is exact for
    /// integers, but one chain of `SQDMULH` + add per tap is already short; kept in tap order.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    pub(super) fn short_prediction_neon(rows: &[[i32; 4]], cv: &[[i32; 8]], order: usize) -> [i32; 4] {
        // SAFETY: NEON is baseline; rows.len() == order and coef.len() >= order (asserted by the caller).
        unsafe {
            let mut acc = vdupq_n_s32((order >> 1) as i32);
            let top = rows.as_ptr().add(order - 1);
            for j in 0..order {
                let v = vld1q_s32(top.sub(j) as *const i32);
                acc = vaddq_s32(acc, vqdmulhq_n_s32(v, cv.get_unchecked(j)[0]));
            }
            let mut out = [0i32; 4];
            vst1q_s32(out.as_mut_ptr(), acc);
            out
        }
    }

    /// Inputs of the per-sample, per-state candidate computation (one lane per state).
    pub(super) struct PerStateIn {
        pub seed: [i32; 4],
        pub lpc_pred: [i32; 4],
        pub n_ar: [i32; 4],
        pub lf_ar: [i32; 4],
        pub shape_now: [i32; 4],
        pub rd: [i32; 4],
    }

    /// Per-sample values shared by all states.
    pub(super) struct PerStateConst {
        pub xq10: i32,
        pub ltp_pred_q14: i32,
        pub n_ltp_q14: i32,
        pub tilt_q14: i32,
        pub lf_shp_q14: i32,
        pub offset_q10: i32,
        pub lambda_q10: i32,
        pub stock: bool,
        pub wrap: bool,
    }

    /// The two candidates per state (`[0]` the better, `[1]` the other) and the next seed.
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct PerStateOut {
        pub seed: [i32; 4],
        pub q: [[i32; 4]; 2],
        pub rd: [[i32; 4]; 2],
        pub diff: [[i32; 4]; 2],
        pub shp: [[i32; 4]; 2],
        pub lf_ar: [[i32; 4]; 2],
        pub exc: [[i32; 4]; 2],
        pub xq: [[i32; 4]; 2],
    }

    #[inline(always)]
    pub(super) fn per_state(i: &PerStateIn, c: &PerStateConst) -> PerStateOut {
        #[cfg(target_arch = "x86_64")]
        if super::lanes_available() {
            // SAFETY: AVX2 detected.
            return unsafe { per_state_avx2(i, c) };
        }
        #[cfg(target_arch = "aarch64")]
        if super::lanes_available() {
            return per_state_neon(i, c);
        }
        per_state_scalar(i, c)
    }

    /// The scalar form, which is the definition: `per_state_avx2` must match it bit for bit.
    pub(super) fn per_state_scalar(i: &PerStateIn, c: &PerStateConst) -> PerStateOut {
        use super::{quant_candidates, rshift_round, sar_round_32, silk_rand, smlawt, smulwb};
        use crate::silk::enc::sigproc::smlabb;
        let mut seed = i.seed;
        for l in 0..4 {
            seed[l] = silk_rand(seed[l]);
        }
        let mut lpc_pred = i.lpc_pred;
        for v in &mut lpc_pred {
            *v = v.wrapping_shl(4);
        }
        let mut n_ar = i.n_ar;
        let mut n_lf = [0i32; 4];
        let mut r_q10 = [0i32; 4];
        for l in 0..4 {
            n_ar[l] = n_ar[l].wrapping_shl(1);
            n_ar[l] = smlawb(n_ar[l], i.lf_ar[l], c.tilt_q14);
            n_ar[l] = n_ar[l].wrapping_shl(2);
            n_lf[l] = smulwb(i.shape_now[l], c.lf_shp_q14);
            n_lf[l] = smlawt(n_lf[l], i.lf_ar[l], c.lf_shp_q14);
            n_lf[l] = n_lf[l].wrapping_shl(2);
            let t2 = c.n_ltp_q14.wrapping_add(lpc_pred[l]);
            let d = if c.wrap {
                t2.wrapping_sub(n_ar[l].wrapping_add(n_lf[l]))
            } else {
                t2.saturating_sub(n_ar[l].saturating_add(n_lf[l]))
            };
            let t = if c.stock { sar_round_32(d, 4) } else { rshift_round(d, 4) };
            let mut r = c.xq10.wrapping_sub(t);
            if seed[l] < 0 {
                r = r.wrapping_neg();
            }
            r_q10[l] = r.clamp(-(31 << 10), 30 << 10);
        }
        let mut o = PerStateOut {
            seed,
            q: [[0; 4]; 2],
            rd: [[0; 4]; 2],
            diff: [[0; 4]; 2],
            shp: [[0; 4]; 2],
            lf_ar: [[0; 4]; 2],
            exc: [[0; 4]; 2],
            xq: [[0; 4]; 2],
        };
        for l in 0..4 {
            let r = r_q10[l];
            let (q1, q2, rd1, rd2) = quant_candidates(r, c.offset_q10, c.lambda_q10);
            let rd1 = smlabb(rd1, r - q1, r - q1) >> 10;
            let rd2 = smlabb(rd2, r - q2, r - q2) >> 10;
            let first = rd1 < rd2;
            o.rd[0][l] = i.rd[l].wrapping_add(if first { rd1 } else { rd2 });
            o.rd[1][l] = i.rd[l].wrapping_add(if first { rd2 } else { rd1 });
            o.q[0][l] = if first { q1 } else { q2 };
            o.q[1][l] = if first { q2 } else { q1 };
        }
        for k in 0..2 {
            for l in 0..4 {
                let mut exc_q14 = o.q[k][l].wrapping_shl(4);
                if seed[l] < 0 {
                    exc_q14 = exc_q14.wrapping_neg();
                }
                let lpc_exc = exc_q14.wrapping_add(c.ltp_pred_q14);
                let xq = lpc_exc.wrapping_add(lpc_pred[l]);
                let diff = xq.wrapping_sub(c.xq10.wrapping_shl(4));
                let s_lf_ar = diff.wrapping_sub(n_ar[l]);
                o.diff[k][l] = diff;
                o.shp[k][l] = if c.wrap { s_lf_ar.wrapping_sub(n_lf[l]) } else { s_lf_ar.saturating_sub(n_lf[l]) };
                o.lf_ar[k][l] = s_lf_ar;
                o.exc[k][l] = lpc_exc;
                o.xq[k][l] = xq;
            }
        }
        o
    }

    /// `(b * (c as i16)) >> 16` per lane (`silk_SMULWB`), exact: the even and odd lanes go through
    /// `_mm_mul_epi32` against `c << 16`, whose product's high dword is the result.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(super) unsafe fn smulwb4(b: __m128i, c16: __m128i) -> __m128i {
        let even = _mm_srli_epi64::<32>(_mm_mul_epi32(b, c16));
        let odd = _mm_mul_epi32(_mm_srli_epi64::<32>(b), c16);
        _mm_blend_epi16::<0b1100_1100>(even, odd)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(super) unsafe fn sat_add4(a: __m128i, b: __m128i) -> __m128i {
        let s = _mm_add_epi32(a, b);
        let ov = _mm_srai_epi32::<31>(_mm_and_si128(_mm_xor_si128(a, s), _mm_xor_si128(b, s)));
        let sat = _mm_xor_si128(_mm_srai_epi32::<31>(a), _mm_set1_epi32(0x7fff_ffff));
        _mm_blendv_epi8(s, sat, ov)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(super) unsafe fn sat_sub4(a: __m128i, b: __m128i) -> __m128i {
        let d = _mm_sub_epi32(a, b);
        let ov = _mm_srai_epi32::<31>(_mm_and_si128(_mm_xor_si128(a, b), _mm_xor_si128(a, d)));
        let sat = _mm_xor_si128(_mm_srai_epi32::<31>(a), _mm_set1_epi32(0x7fff_ffff));
        _mm_blendv_epi8(d, sat, ov)
    }

    /// Sign-extends the low 16 bits of each lane (`as i16 as i32`).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn low16(a: __m128i) -> __m128i {
        _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(a))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn per_state_avx2(i: &PerStateIn, c: &PerStateConst) -> PerStateOut {
        let ld = |v: &[i32; 4]| _mm_loadu_si128(v.as_ptr() as *const __m128i);
        let st = |v: __m128i| {
            let mut o = [0i32; 4];
            _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, v);
            o
        };
        let set = |x: i32| _mm_set1_epi32(x);
        // seed = silk_rand(seed)
        let seed = _mm_add_epi32(set(907633515), _mm_mullo_epi32(ld(&i.seed), set(196314165)));
        let neg = _mm_srai_epi32::<31>(seed); // all ones where seed < 0
        let cond_neg = |v: __m128i| _mm_sub_epi32(_mm_xor_si128(v, neg), neg);
        let lpc_pred = _mm_slli_epi32::<4>(ld(&i.lpc_pred));
        let lf_ar = ld(&i.lf_ar);
        // n_AR = (smlawb((n_AR << 1), lf_AR, tilt)) << 2
        let tilt = set((c.tilt_q14 as i16 as i32) << 16);
        let n_ar = _mm_slli_epi32::<2>(_mm_add_epi32(_mm_slli_epi32::<1>(ld(&i.n_ar)), smulwb4(lf_ar, tilt)));
        // n_LF = (smulwb(shape, lf_shp) + smlawt(.., lf_AR, lf_shp)) << 2
        let lo = set((c.lf_shp_q14 as i16 as i32) << 16);
        let hi = set(c.lf_shp_q14 & !0xffff); // (lf_shp >> 16) << 16
        let n_lf = _mm_slli_epi32::<2>(_mm_add_epi32(smulwb4(ld(&i.shape_now), lo), smulwb4(lf_ar, hi)));
        let t1 = sat_add4(n_ar, n_lf);
        let t2 = _mm_add_epi32(set(c.n_ltp_q14), lpc_pred);
        let d = sat_sub4(t2, t1);
        let t = if c.stock {
            _mm_srai_epi32::<4>(_mm_add_epi32(d, set(8)))
        } else {
            _mm_srai_epi32::<1>(_mm_add_epi32(_mm_srai_epi32::<3>(d), set(1)))
        };
        let r = cond_neg(_mm_sub_epi32(set(c.xq10), t));
        let r = _mm_min_epi32(_mm_max_epi32(r, set(-(31 << 10))), set(30 << 10));
        // --- quant_candidates, branch-free
        let off = set(c.offset_q10);
        let lam = set(c.lambda_q10 as i16 as i32);
        let q1_q10 = _mm_sub_epi32(r, off);
        let mut q1_q0 = _mm_srai_epi32::<10>(q1_q10);
        if c.lambda_q10 > 2048 {
            let rdo = set(c.lambda_q10 / 2 - 512);
            let nrdo = set(-(c.lambda_q10 / 2 - 512));
            let up = _mm_cmpgt_epi32(q1_q10, rdo);
            let dn = _mm_cmpgt_epi32(nrdo, q1_q10);
            let neg1 = _mm_srai_epi32::<31>(q1_q10); // q1_q10 < 0 -> -1, else 0
            let mid = neg1;
            let a = _mm_srai_epi32::<10>(_mm_sub_epi32(q1_q10, rdo));
            let b = _mm_srai_epi32::<10>(_mm_add_epi32(q1_q10, rdo));
            q1_q0 = _mm_blendv_epi8(_mm_blendv_epi8(mid, b, dn), a, up);
        }
        let zero = _mm_setzero_si128();
        let one = set(1024);
        let adj = set(super::QUANT_LEVEL_ADJUST_Q10);
        let m_pos = _mm_cmpgt_epi32(q1_q0, zero);
        let m_zero = _mm_cmpeq_epi32(q1_q0, zero);
        let m_m1 = _mm_cmpeq_epi32(q1_q0, set(-1));
        // case > 0
        let p_q1 = _mm_add_epi32(_mm_sub_epi32(_mm_slli_epi32::<10>(q1_q0), adj), off);
        let p_q2 = _mm_add_epi32(p_q1, one);
        // case == 0
        let z_q1 = off;
        let z_q2 = _mm_sub_epi32(_mm_add_epi32(off, one), adj);
        // case == -1
        let m_q2 = off;
        let m_q1 = _mm_sub_epi32(m_q2, _mm_sub_epi32(one, adj));
        // case < -1
        let n_q1 = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32::<10>(q1_q0), adj), off);
        let n_q2 = _mm_add_epi32(n_q1, one);
        let sel = |p, z, m, n| _mm_blendv_epi8(_mm_blendv_epi8(_mm_blendv_epi8(n, m, m_m1), z, m_zero), p, m_pos);
        let q1 = sel(p_q1, z_q1, m_q1, n_q1);
        let q2 = sel(p_q2, z_q2, m_q2, n_q2);
        // rd = smulbb(+-q, lambda): q1 is negated for q1_q0 < 0, q2 only for q1_q0 < -1
        let neg_q1 = _mm_cmpgt_epi32(zero, q1_q0);
        let neg_q2 = _mm_cmpgt_epi32(set(-1), q1_q0);
        let flip = |v: __m128i, m: __m128i| _mm_sub_epi32(_mm_xor_si128(v, m), m);
        let sq = |e: __m128i| {
            let l = low16(e);
            _mm_mullo_epi32(l, l)
        };
        let rd1 = _mm_srai_epi32::<10>(_mm_add_epi32(
            _mm_mullo_epi32(low16(flip(q1, neg_q1)), lam),
            sq(_mm_sub_epi32(r, q1)),
        ));
        let rd2 = _mm_srai_epi32::<10>(_mm_add_epi32(
            _mm_mullo_epi32(low16(flip(q2, neg_q2)), lam),
            sq(_mm_sub_epi32(r, q2)),
        ));
        let first = _mm_cmpgt_epi32(rd2, rd1); // rd1 < rd2
        let rd_in = ld(&i.rd);
        let rd_a = _mm_add_epi32(rd_in, _mm_blendv_epi8(rd2, rd1, first));
        let rd_b = _mm_add_epi32(rd_in, _mm_blendv_epi8(rd1, rd2, first));
        let qa = _mm_blendv_epi8(q2, q1, first);
        let qb = _mm_blendv_epi8(q1, q2, first);
        let xq10_16 = set(c.xq10.wrapping_shl(4));
        let ltp = set(c.ltp_pred_q14);
        let tail = |q: __m128i| {
            let exc = _mm_add_epi32(cond_neg(_mm_slli_epi32::<4>(q)), ltp);
            let xq = _mm_add_epi32(exc, lpc_pred);
            let diff = _mm_sub_epi32(xq, xq10_16);
            let s_lf = _mm_sub_epi32(diff, n_ar);
            (st(diff), st(sat_sub4(s_lf, n_lf)), st(s_lf), st(exc), st(xq))
        };
        let (da, sa, la, ea, xa) = tail(qa);
        let (db, sb, lb, eb, xb) = tail(qb);
        PerStateOut {
            seed: st(seed),
            q: [st(qa), st(qb)],
            rd: [st(rd_a), st(rd_b)],
            diff: [da, db],
            shp: [sa, sb],
            lf_ar: [la, lb],
            exc: [ea, eb],
            xq: [xa, xb],
        }
    }

    /// `per_state_avx2` in NEON: the same branch-free steps, with native saturating adds and
    /// `SQDMULH` for the 32x16 products.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn per_state_neon(i: &PerStateIn, c: &PerStateConst) -> PerStateOut {
        let r = per_state_regs(i, c);
        // SAFETY: NEON is baseline on aarch64; every pointer is a local [i32; 4].
        unsafe {
            let st = |v: int32x4_t| {
                let mut o = [0i32; 4];
                vst1q_s32(o.as_mut_ptr(), v);
                o
            };
            PerStateOut {
                seed: st(r.seed),
                q: r.q.map(st),
                rd: r.rd.map(st),
                diff: r.diff.map(st),
                shp: r.shp.map(st),
                lf_ar: r.lf_ar.map(st),
                exc: r.exc.map(st),
                xq: r.xq.map(st),
            }
        }
    }

    /// `PerStateOut` kept in registers, for the decision step of `decide_neon`.
    #[cfg(target_arch = "aarch64")]
    pub(super) struct PerStateRegs {
        pub seed: int32x4_t,
        pub q: [int32x4_t; 2],
        pub rd: [int32x4_t; 2],
        pub diff: [int32x4_t; 2],
        pub shp: [int32x4_t; 2],
        pub lf_ar: [int32x4_t; 2],
        pub exc: [int32x4_t; 2],
        pub xq: [int32x4_t; 2],
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    pub(super) fn per_state_regs(i: &PerStateIn, c: &PerStateConst) -> PerStateRegs {
        // SAFETY: NEON is baseline on aarch64; every pointer is a local [i32; 4].
        unsafe {
            let ld = |v: &[i32; 4]| vld1q_s32(v.as_ptr());
            per_state_v(ld(&i.seed), ld(&i.lpc_pred), ld(&i.n_ar), ld(&i.lf_ar), ld(&i.shape_now), ld(&i.rd), c)
        }
    }

    /// `per_state_regs` on vectors (one lane per state).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn per_state_v(
        seed_in: int32x4_t,
        lpc_pred_in: int32x4_t,
        n_ar_in: int32x4_t,
        lf_ar_in: int32x4_t,
        shape_now: int32x4_t,
        rd_in: int32x4_t,
        c: &PerStateConst,
    ) -> PerStateRegs {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            let st = |v: int32x4_t| v;
            let set = |x: i32| vdupq_n_s32(x);
            let sel = |m: uint32x4_t, a: int32x4_t, b: int32x4_t| vbslq_s32(m, a, b); // m ? a : b
                                                                                      // seed = silk_rand(seed)
            let seed = vmlaq_s32(set(907633515), seed_in, set(196314165));
            let neg = vshrq_n_s32::<31>(seed); // all ones where seed < 0
            let cond_neg = |v: int32x4_t| vsubq_s32(veorq_s32(v, neg), neg);
            let lpc_pred = vshlq_n_s32::<4>(lpc_pred_in);
            let lf_ar = lf_ar_in;
            let n_ar = vshlq_n_s32::<2>(vaddq_s32(vshlq_n_s32::<1>(n_ar_in), smulw4(lf_ar, c15(c.tilt_q14))));
            let hi = set((c.lf_shp_q14 >> 16) << 15); // SMLAWT: the top half of lf_shp
            let n_lf = vshlq_n_s32::<2>(vaddq_s32(smulw4(shape_now, c15(c.lf_shp_q14)), smulw4(lf_ar, hi)));
            let t2 = vaddq_s32(set(c.n_ltp_q14), lpc_pred);
            let sub = |a: int32x4_t, b: int32x4_t| if c.wrap { vsubq_s32(a, b) } else { vqsubq_s32(a, b) };
            let d = sub(t2, if c.wrap { vaddq_s32(n_ar, n_lf) } else { vqaddq_s32(n_ar, n_lf) });
            let t = if c.stock {
                vshrq_n_s32::<4>(vaddq_s32(d, set(8)))
            } else {
                vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<3>(d), set(1)))
            };
            let r = cond_neg(vsubq_s32(set(c.xq10), t));
            let r = vminq_s32(vmaxq_s32(r, set(-(31 << 10))), set(30 << 10));
            // --- quant_candidates, branch-free
            let off = set(c.offset_q10);
            let lam = set(c.lambda_q10 as i16 as i32);
            let q1_q10 = vsubq_s32(r, off);
            let mut q1_q0 = vshrq_n_s32::<10>(q1_q10);
            if c.lambda_q10 > 2048 {
                let rdo = set(c.lambda_q10 / 2 - 512);
                let nrdo = set(-(c.lambda_q10 / 2 - 512));
                let up = vcgtq_s32(q1_q10, rdo);
                let dn = vcgtq_s32(nrdo, q1_q10);
                let mid = vshrq_n_s32::<31>(q1_q10); // q1_q10 < 0 -> -1, else 0
                let a = vshrq_n_s32::<10>(vsubq_s32(q1_q10, rdo));
                let b = vshrq_n_s32::<10>(vaddq_s32(q1_q10, rdo));
                q1_q0 = sel(up, a, sel(dn, b, mid));
            }
            let zero = set(0);
            let one = set(1024);
            let adj = set(super::QUANT_LEVEL_ADJUST_Q10);
            let m_pos = vcgtq_s32(q1_q0, zero);
            let m_zero = vceqq_s32(q1_q0, zero);
            let m_m1 = vceqq_s32(q1_q0, set(-1));
            let p_q1 = vaddq_s32(vsubq_s32(vshlq_n_s32::<10>(q1_q0), adj), off);
            let p_q2 = vaddq_s32(p_q1, one);
            let z_q1 = off;
            let z_q2 = vsubq_s32(vaddq_s32(off, one), adj);
            let m_q2 = off;
            let m_q1 = vsubq_s32(m_q2, vsubq_s32(one, adj));
            let n_q1 = vaddq_s32(vaddq_s32(vshlq_n_s32::<10>(q1_q0), adj), off);
            let n_q2 = vaddq_s32(n_q1, one);
            let pick = |p, z, m, n| sel(m_pos, p, sel(m_zero, z, sel(m_m1, m, n)));
            let q1 = pick(p_q1, z_q1, m_q1, n_q1);
            let q2 = pick(p_q2, z_q2, m_q2, n_q2);
            // rd = smulbb(+-q, lambda): q1 is negated for q1_q0 < 0, q2 only for q1_q0 < -1
            let neg_q1 = vreinterpretq_s32_u32(vcltq_s32(q1_q0, zero));
            let neg_q2 = vreinterpretq_s32_u32(vcltq_s32(q1_q0, set(-1)));
            let flip = |v: int32x4_t, m: int32x4_t| vsubq_s32(veorq_s32(v, m), m);
            let low16 = |a: int32x4_t| vshrq_n_s32::<16>(vshlq_n_s32::<16>(a));
            let sq = |e: int32x4_t| {
                let l = low16(e);
                vmulq_s32(l, l)
            };
            let rd1 = vshrq_n_s32::<10>(vaddq_s32(vmulq_s32(low16(flip(q1, neg_q1)), lam), sq(vsubq_s32(r, q1))));
            let rd2 = vshrq_n_s32::<10>(vaddq_s32(vmulq_s32(low16(flip(q2, neg_q2)), lam), sq(vsubq_s32(r, q2))));
            let first = vcgtq_s32(rd2, rd1); // rd1 < rd2
            let rd_a = vaddq_s32(rd_in, sel(first, rd1, rd2));
            let rd_b = vaddq_s32(rd_in, sel(first, rd2, rd1));
            let qa = sel(first, q1, q2);
            let qb = sel(first, q2, q1);
            let xq10_16 = set(c.xq10.wrapping_shl(4));
            let ltp = set(c.ltp_pred_q14);
            let tail = |q: int32x4_t| {
                let exc = vaddq_s32(cond_neg(vshlq_n_s32::<4>(q)), ltp);
                let xq = vaddq_s32(exc, lpc_pred);
                let diff = vsubq_s32(xq, xq10_16);
                let s_lf = vsubq_s32(diff, n_ar);
                (st(diff), st(sub(s_lf, n_lf)), st(s_lf), st(exc), st(xq))
            };
            let (da, sa, la, ea, xa) = tail(qa);
            let (db, sb, lb, eb, xb) = tail(qb);
            PerStateRegs {
                seed: st(seed),
                q: [st(qa), st(qb)],
                rd: [st(rd_a), st(rd_b)],
                diff: [da, db],
                shp: [sa, sb],
                lf_ar: [la, lb],
                exc: [ea, eb],
                xq: [xa, xb],
            }
        }
    }

    /// `row[dst] = row[src]` in every row of every array (lane `dst` takes lane `src`).
    #[inline(always)]
    pub(super) fn copy_lane<const N: usize>(arrays: [&mut [[i32; 4]]; N], dst: usize, src: usize) {
        debug_assert!(dst < 4 && src < 4);
        #[cfg(target_arch = "x86_64")]
        if super::lanes_available() {
            // SAFETY: AVX2 detected; dst and src are lane indices below 4.
            return unsafe { copy_lane_avx2(arrays, dst & 3, src & 3) };
        }
        #[cfg(target_arch = "aarch64")]
        if super::lanes_available() {
            // SAFETY: NEON is baseline; dst and src are lane indices below 4.
            return unsafe { copy_lane_neon(arrays, dst & 3, src & 3) };
        }
        for rows in arrays {
            for row in rows {
                row[dst] = row[src];
            }
        }
    }

    /// One `TBL` per row: a byte permutation that keeps every lane but `dst`, which takes `src`.
    /// A whole-row load and store, so the next whole-row load (the state kernels') forwards from it,
    /// where the scalar copy's 4-byte stores would stall it.
    #[cfg(target_arch = "aarch64")]
    pub(super) unsafe fn copy_lane_neon<const N: usize>(arrays: [&mut [[i32; 4]]; N], dst: usize, src: usize) {
        let mut idx: [u8; 16] = std::array::from_fn(|b| b as u8);
        for b in 0..4 {
            idx[4 * dst + b] = (4 * src + b) as u8;
        }
        let tbl = vld1q_u8(idx.as_ptr());
        for rows in arrays {
            for row in rows {
                let p = row.as_mut_ptr();
                vst1q_s32(p, vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(vld1q_s32(p)), tbl)));
            }
        }
    }

    /// Two rows (8 dwords) per step: one permute puts `src` into `dst` and keeps the other lanes.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn copy_lane_avx2<const N: usize>(arrays: [&mut [[i32; 4]]; N], dst: usize, src: usize) {
        let mut idx = [0, 1, 2, 3, 4, 5, 6, 7];
        idx[dst] = src as i32;
        idx[dst + 4] = src as i32 + 4;
        let perm = _mm256_loadu_si256(idx.as_ptr() as *const __m256i);
        for rows in arrays {
            let n = rows.len();
            let p = rows.as_mut_ptr() as *mut i32;
            let mut r = 0;
            while r + 2 <= n {
                let v = _mm256_loadu_si256(p.add(4 * r) as *const __m256i);
                _mm256_storeu_si256(p.add(4 * r) as *mut __m256i, _mm256_permutevar8x32_epi32(v, perm));
                r += 2;
            }
            if r < n {
                rows[r][dst] = rows[r][src];
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn high_dwords(v: __m256i) -> [i32; 4] {
        let h = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7)));
        let mut out = [0i32; 4];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, h);
        out
    }

    /// The warped AR noise-shaping filter of `quantizer_del_dec` for 4 states:
    /// updates `s_ar2` and returns `(n_AR before the << 1, last tmp1)`, with the
    /// last tap already accumulated.
    #[inline(always)]
    pub(super) fn warped_ar(
        s_ar2: &mut [[i32; 4]],
        diff: [i32; 4],
        ar: &[i16],
        arv: &[[i32; 8]],
        order: usize,
        w: i32,
    ) -> ([i32; 4], [i32; 4]) {
        #[cfg(target_arch = "x86_64")]
        if super::lanes_available() {
            // SAFETY: AVX2 detected; order <= s_ar2.len() - 1 (even, <= 24) and arv.len() >= order.
            // The orders of complexity 4 to 10 as constants, so the tap loop is unrolled (its exit
            // branch was a regular mispredict).
            return unsafe {
                match order {
                    24 => warped_ar_avx2::<24>(s_ar2, diff, arv, order, w),
                    20 => warped_ar_avx2::<20>(s_ar2, diff, arv, order, w),
                    16 => warped_ar_avx2::<16>(s_ar2, diff, arv, order, w),
                    _ => warped_ar_avx2::<0>(s_ar2, diff, arv, order, w),
                }
            };
        }
        #[cfg(target_arch = "aarch64")]
        if super::lanes_available() {
            return match order {
                24 => warped_ar_neon::<24>(s_ar2, diff, arv, order, w),
                20 => warped_ar_neon::<20>(s_ar2, diff, arv, order, w),
                16 => warped_ar_neon::<16>(s_ar2, diff, arv, order, w),
                _ => warped_ar_neon::<0>(s_ar2, diff, arv, order, w),
            };
        }
        let mut tmp2 = [0i32; 4];
        let mut tmp1 = [0i32; 4];
        for l in 0..4 {
            tmp2[l] = smlawb(diff[l], s_ar2[0][l], w);
            tmp1[l] = smlawb(s_ar2[0][l], s_ar2[1][l].wrapping_sub(tmp2[l]), w);
        }
        s_ar2[0] = tmp2;
        let mut n_ar = [(order >> 1) as i32; 4];
        for l in 0..4 {
            n_ar[l] = smlawb(n_ar[l], tmp2[l], ar[0] as i32);
        }
        let mut j = 2;
        while j < order {
            let (sj1, sj, sj_1) = (s_ar2[j - 1], s_ar2[j], s_ar2[j + 1]);
            for l in 0..4 {
                tmp2[l] = smlawb(sj1[l], sj[l].wrapping_sub(tmp1[l]), w);
                n_ar[l] = smlawb(n_ar[l], tmp1[l], ar[j - 1] as i32);
            }
            s_ar2[j - 1] = tmp1;
            for l in 0..4 {
                tmp1[l] = smlawb(sj[l], sj_1[l].wrapping_sub(tmp2[l]), w);
                n_ar[l] = smlawb(n_ar[l], tmp2[l], ar[j] as i32);
            }
            s_ar2[j] = tmp2;
            j += 2;
        }
        s_ar2[order - 1] = tmp1;
        for l in 0..4 {
            n_ar[l] = smlawb(n_ar[l], tmp1[l], ar[order - 1] as i32);
        }
        (n_ar, tmp1)
    }

    /// The recurrence `tmp2 = s[j-1] + ((s[j] - tmp1) * w >> 16)` is the critical path. Its values
    /// live in the low dwords of 64-bit lanes, which is all `_mm256_mul_epi32` reads, so one step
    /// is sub, mul, `srli 32`, add (no sign extension or packing on the chain); only the stores
    /// back to `s_ar2` pack the low dwords.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn warped_ar_avx2<const O: usize>(
        s_ar2: &mut [[i32; 4]],
        diff: [i32; 4],
        arv: &[[i32; 8]],
        order: usize,
        w: i32,
    ) -> ([i32; 4], [i32; 4]) {
        // `O` is the order when known at compile time, 0 otherwise
        let order = if O > 0 { O } else { order };
        let p = s_ar2.as_mut_ptr();
        // row -> 64-bit lanes (value in the low dword)
        let ld = |r: *const [i32; 4]| _mm256_cvtepi32_epi64(_mm_loadu_si128(r as *const __m128i));
        let lo = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        let pack = |v: __m256i| _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v, lo));
        let st = |k: usize, v: __m256i| _mm_storeu_si128((*p.add(k)).as_mut_ptr() as *mut __m128i, pack(v));
        let wv = _mm256_set1_epi32(((w as i16) as i32) << 16);
        // a + ((b * w) >> 16), low dwords
        let smlaw = |a: __m256i, b: __m256i| _mm256_add_epi32(a, _mm256_srli_epi64::<32>(_mm256_mul_epi32(b, wv)));
        let s0 = ld(p);
        let mut tmp2 = smlaw(ld(diff.as_ptr() as *const [i32; 4]), s0);
        let mut tmp1 = smlaw(s0, _mm256_sub_epi32(ld(p.add(1)), tmp2));
        st(0, tmp2);
        // n_AR in the high dwords of the products, summed as 32-bit lanes
        let mut acc = _mm256_set1_epi64x(((order >> 1) as i64) << 32);
        let mac = |acc: __m256i, x: __m256i, k: usize| {
            let c = _mm256_loadu_si256(arv.as_ptr().add(k) as *const __m256i);
            _mm256_add_epi32(acc, _mm256_mul_epi32(x, c))
        };
        acc = mac(acc, tmp2, 0);
        let mut j = 2;
        while j < order {
            let sj = ld(p.add(j));
            tmp2 = smlaw(ld(p.add(j - 1)), _mm256_sub_epi32(sj, tmp1));
            acc = mac(acc, tmp1, j - 1);
            st(j - 1, tmp1);
            tmp1 = smlaw(sj, _mm256_sub_epi32(ld(p.add(j + 1)), tmp2));
            acc = mac(acc, tmp2, j);
            st(j, tmp2);
            j += 2;
        }
        st(order - 1, tmp1);
        acc = mac(acc, tmp1, order - 1);
        let mut t1 = [0i32; 4];
        _mm_storeu_si128(t1.as_mut_ptr() as *mut __m128i, pack(tmp1));
        (high_dwords(acc), t1)
    }
    /// `warped_ar` in NEON: one row is one `int32x4_t`, the chain step is sub, `SQDMULH`, add.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn warped_ar_neon<const O: usize>(
        s_ar2: &mut [[i32; 4]],
        diff: [i32; 4],
        arv: &[[i32; 8]],
        order: usize,
        w: i32,
    ) -> ([i32; 4], [i32; 4]) {
        let order = if O > 0 { O } else { order };
        assert!(order >= 2 && order <= s_ar2.len() && arv.len() >= order);
        // SAFETY: NEON is baseline; rows 0..=order of s_ar2 and taps 0..order of ar exist (asserted).
        unsafe {
            let p = s_ar2.as_mut_ptr() as *mut i32;
            let ld = |k: usize| vld1q_s32(p.add(4 * k));
            let st = |k: usize, v: int32x4_t| vst1q_s32(p.add(4 * k), v);
            let wv = c15(w);
            let smlaw = |a: int32x4_t, b: int32x4_t| vaddq_s32(a, smulw4(b, wv));
            let mac =
                |acc: int32x4_t, x: int32x4_t, k: usize| vaddq_s32(acc, vqdmulhq_n_s32(x, arv.get_unchecked(k)[0]));
            let s0 = ld(0);
            let mut tmp2 = smlaw(vld1q_s32(diff.as_ptr()), s0);
            let mut tmp1 = smlaw(s0, vsubq_s32(ld(1), tmp2));
            st(0, tmp2);
            let mut acc = mac(vdupq_n_s32((order >> 1) as i32), tmp2, 0);
            let mut j = 2;
            while j < order {
                let sj = ld(j);
                tmp2 = smlaw(ld(j - 1), vsubq_s32(sj, tmp1));
                acc = mac(acc, tmp1, j - 1);
                st(j - 1, tmp1);
                tmp1 = smlaw(sj, vsubq_s32(ld(j + 1), tmp2));
                acc = mac(acc, tmp2, j);
                st(j, tmp2);
                j += 2;
            }
            st(order - 1, tmp1);
            acc = mac(acc, tmp1, order - 1);
            let (mut n, mut t1) = ([0i32; 4], [0i32; 4]);
            vst1q_s32(n.as_mut_ptr(), acc);
            vst1q_s32(t1.as_mut_ptr(), tmp1);
            (n, t1)
        }
    }
}

#[cfg(test)]
mod lane_tests {
    use super::*;

    /// The valid-lane mask of `decide_neon` has exactly `n_states` leading lanes set.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn valid_lanes_match_state_count() {
        for n in 3..=4usize {
            let m = VALID_LANES[n & 1];
            assert_eq!(m.iter().filter(|&&v| v != 0).count(), n);
            assert!(m[..n].iter().all(|&v| v == u32::MAX));
        }
    }

    /// `quantizer_regs` against `quantizer_lanes_any`, subframe after subframe on the same
    /// state: every output, delay line and filter state.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn register_loop_matches_lane_loop() {
        if !lanes_available() {
            return;
        }
        fn run<const O: usize>(seed: &mut u64, trial: usize) -> usize {
            let small = |seed: &mut u64, bits: u32| rng(seed) >> (32 - bits);
            let n_states = 3 + trial % 2;
            let len = [40usize, 60, 80][trial / 2 % 3];
            let voiced = trial.is_multiple_of(3);
            let lag = if trial % 3 == 2 { 0 } else { 60 + small(seed, 8).rem_euclid(200) };
            let delay = if trial.is_multiple_of(5) { DECISION_DELAY } else { 30 + trial % 10 };
            let amp = [14u32, 20, 26, 30][trial / 7 % 4]; // up to large, saturating states
            let mut dd = Box::new(DdLanes {
                s_lpc: [[0; 4]; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
                s_ar2: [[0; 4]; MAX_SHAPE_LPC_ORDER],
                rand_state: [[0; 4]; DECISION_DELAY],
                q_q10: [[0; 4]; DECISION_DELAY],
                xq_q14: [[0; 4]; DECISION_DELAY],
                pred_q15: [[0; 4]; DECISION_DELAY],
                shape_q14: [[0; 4]; DECISION_DELAY],
                lf_ar: [small(seed, amp); 4],
                diff: [small(seed, amp); 4],
                seed: [0, 1, 2, 3],
                seed_init: [0, 1, 2, 3],
                rd: [0; 4],
                column: std::array::from_fn(|k| [k as u8; DECISION_DELAY]),
            });
            for j in 0..NSQ_LPC_BUF_LENGTH {
                dd.s_lpc[j] = [small(seed, amp); 4];
            }
            for j in 0..MAX_SHAPE_LPC_ORDER {
                dd.s_ar2[j] = [small(seed, amp); 4];
            }
            let mut nsq = NsqState::new();
            for v in nsq.s_ltp_shp_q14.iter_mut() {
                *v = small(seed, amp);
            }
            nsq.s_ltp_shp_buf_idx = 320;
            nsq.s_ltp_buf_idx = 320;
            let mut ltp: Vec<i32> = (0..640).map(|_| small(seed, amp + 1)).collect();
            let mut gains = [1 << 10; DECISION_DELAY];
            let mut slot = 0usize;
            let mut pulses = vec![0i8; 320];
            let (mut dd2, mut nsq2, mut ltp2) = (dd.clone(), nsq.clone(), ltp.clone());
            let (mut gains2, mut slot2, mut pulses2) = (gains, slot, pulses.clone());
            let mut taken = 0;
            for k in 0..4 {
                let x: Vec<i32> = (0..len).map(|_| small(seed, [12, 16, 18, 22][trial / 3 % 4])).collect();
                let a: Vec<i16> = (0..16).map(|j| (small(seed, 13) >> (j / 4)) as i16).collect();
                let b: Vec<i16> = (0..5).map(|_| small(seed, 13) as i16).collect();
                let ar: Vec<i16> = (0..24).map(|j| (small(seed, 14) >> (j / 6)) as i16).collect();
                let q = QuantArgs {
                    signal_type: if voiced { TYPE_VOICED } else { 1 },
                    p_off: k * len,
                    xq_off: 320 + k * len,
                    lag,
                    harm_packed_q14: harm_packed(small(seed, 14).abs()),
                    tilt_q14: small(seed, 14),
                    lf_shp_q14: rng(seed),
                    gain_q16: (1 << 16) + small(seed, 24).abs(),
                    lambda_q10: [900, 1500, 2048, 2049, 3000, 9000, 32767, 0][(trial + k) % 8],
                    offset_q10: [32, 100, 240][trial % 3],
                    length: len,
                    subfr: k,
                    shaping_order: O,
                    predict_order: [10, 16][trial / 5 % 2],
                    warping_q16: small(seed, 15).abs(),
                    delay,
                    n_states,
                    stock: cfg!(target_arch = "x86_64") && trial / 11 % 2 == 1,
                    wrap: cfg!(target_arch = "aarch64") && trial / 11 % 2 == 1,
                };
                let done = quantizer_regs::<O>(
                    &mut nsq, &mut dd, &x, &mut pulses, &mut ltp, &mut gains, &a, &b, &ar, &q, &mut slot,
                );
                if !done {
                    return taken;
                }
                taken += 1;
                quantizer_lanes_any(
                    &mut nsq2, &mut dd2, &x, &mut pulses2, &mut ltp2, &mut gains2, &a, &b, &ar, &q, &mut slot2,
                );
                let what = format!("trial {trial} subframe {k} order {O}");
                assert_eq!(pulses, pulses2, "pulses, {what}");
                assert!(nsq.xq == nsq2.xq && nsq.s_ltp_shp_q14 == nsq2.s_ltp_shp_q14 && ltp == ltp2, "{what}");
                assert_eq!((slot, gains), (slot2, gains2), "{what}");
                assert_eq!(
                    (nsq.s_ltp_buf_idx, nsq.s_ltp_shp_buf_idx),
                    (nsq2.s_ltp_buf_idx, nsq2.s_ltp_shp_buf_idx),
                    "{what}"
                );
                let base = |d: &DdLanes| d.rd[..n_states].iter().copied().min().unwrap();
                let (m, m2) = (base(&dd), base(&dd2));
                for l in 0..n_states {
                    assert_eq!(dd.rd[l] - m, dd2.rd[l] - m2, "rd {l}, {what}");
                    let lane = |d: &DdLanes| (d.lf_ar[l], d.diff[l], d.seed[l], d.seed_init[l], d.column[l]);
                    assert_eq!(lane(&dd), lane(&dd2), "state {l}, {what}");
                    assert!((0..O).all(|j| dd.s_ar2[j][l] == dd2.s_ar2[j][l]), "s_ar2 {l}, {what}");
                    // both the rows the next subframe reads and those the end of a frame reads
                    assert!(
                        (0..NSQ_LPC_BUF_LENGTH)
                            .flat_map(|j| [j, len + j])
                            .all(|j| dd.s_lpc[j][l] == dd2.s_lpc[j][l]),
                        "s_lpc {l}, {what}"
                    );
                    for t in 0..DECISION_DELAY {
                        let row = |d: &DdLanes| {
                            (d.rand_state[t][l], d.q_q10[t][l], d.xq_q14[t][l], d.pred_q15[t][l], d.shape_q14[t][l])
                        };
                        assert_eq!(row(&dd), row(&dd2), "slot {t} lane {l}, {what}");
                    }
                }
            }
            taken
        }
        let mut seed = 31u64;
        let mut taken = 0;
        for trial in 0..6000 {
            taken += run::<20>(&mut seed, trial) + run::<24>(&mut seed, trial);
        }
        assert!(taken > 40_000, "only {taken} subframes went through the register loop");
    }

    fn rng(seed: &mut u64) -> i32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = (*seed >> 32) as i32;
        // mix full-range values with small ones
        match *seed & 3 {
            0 => v,
            1 => v >> 8,
            2 => v >> 18,
            _ => [i32::MIN, i32::MAX, -1, 0, 1][(*seed >> 8) as usize % 5],
        }
    }

    /// The AVX2 / NEON lane kernels equal the scalar `smlawb` formulas bit for bit.
    /// `x4::copy_lane` against the per-row scalar copy, for odd and even row counts.
    #[test]
    fn copy_lane_matches_scalar() {
        let mut seed = 5u64;
        let lens = [0usize, 1, 2, 3, 16, 40, 41, 100];
        for trial in 0..2000 {
            let (dst, src) = (trial % 4, (trial / 4) % 4);
            let make = |seed: &mut u64, n: usize| -> Vec<[i32; 4]> {
                (0..n).map(|_| std::array::from_fn(|_| rng(seed))).collect()
            };
            let mut a: Vec<Vec<[i32; 4]>> = (0..2).map(|k| make(&mut seed, lens[(trial + k) % lens.len()])).collect();
            let mut want = a.clone();
            for rows in &mut want {
                for row in rows {
                    row[dst] = row[src];
                }
            }
            let mut it = a.iter_mut().map(|v| v.as_mut_slice());
            let arrays: [&mut [[i32; 4]]; 2] = std::array::from_fn(|_| it.next().unwrap());
            x4::copy_lane(arrays, dst, src);
            assert_eq!(a, want, "trial {trial}");
        }
    }

    /// `per_state_avx2` / `per_state_neon` against its scalar definition over plausible and extreme inputs.
    #[test]
    fn per_state_matches_scalar() {
        if !lanes_available() {
            return;
        }
        let mut seed = 77u64;
        let offsets = [-100i32, 0, 25, 100, 240, 1024];
        for trial in 0..200_000 {
            // odd trials: small values, so the residual covers the whole +-31 << 10 range unclamped
            let sh = if trial % 2 == 1 { 12 } else { 0 };
            let v = |seed: &mut u64| -> [i32; 4] { std::array::from_fn(|_| rng(seed) >> sh) };
            let input = x4::PerStateIn {
                seed: v(&mut seed),
                lpc_pred: v(&mut seed),
                n_ar: v(&mut seed),
                lf_ar: v(&mut seed),
                shape_now: v(&mut seed),
                rd: v(&mut seed),
            };
            let lambda = [0, 600, 1500, 2048, 2049, 3000, 5000, rng(&mut seed).abs() % 9000][trial % 8];
            let c = x4::PerStateConst {
                xq10: (rng(&mut seed) >> 10) >> (sh / 2),
                ltp_pred_q14: rng(&mut seed) >> sh,
                n_ltp_q14: rng(&mut seed) >> sh,
                tilt_q14: rng(&mut seed) >> 14,
                lf_shp_q14: rng(&mut seed),
                offset_q10: offsets[trial % offsets.len()],
                lambda_q10: lambda,
                stock: trial % 3 == 0,
                wrap: cfg!(target_arch = "aarch64") && trial % 5 < 2,
            };
            assert_eq!(x4::per_state(&input, &c), x4::per_state_scalar(&input, &c), "trial {trial}");
        }
    }

    #[test]
    fn x4_kernels_match_scalar() {
        if !lanes_available() {
            return;
        }
        let mut seed = 99u64;
        for trial in 0..20_000 {
            let order = [10usize, 16][trial % 2];
            let rows: Vec<[i32; 4]> = (0..order).map(|_| std::array::from_fn(|_| rng(&mut seed))).collect();
            let coef: Vec<i16> = (0..16).map(|_| rng(&mut seed) as i16).collect();
            let mut want = [(order >> 1) as i32; 4];
            for j in 0..order {
                for l in 0..4 {
                    want[l] = smlawb(want[l], rows[order - 1 - j][l], coef[j] as i32);
                }
            }
            assert_eq!(
                x4::short_prediction(&rows, &coef[..order], &x4::coef_vectors::<16>(&coef[..order]), order),
                want,
                "short_prediction trial {trial}"
            );

            let sorder = [12usize, 14, 16, 20, 24][trial % 5];
            let s_ar2: Vec<[i32; 4]> =
                (0..MAX_SHAPE_LPC_ORDER).map(|_| std::array::from_fn(|_| rng(&mut seed))).collect();
            let diff: [i32; 4] = std::array::from_fn(|_| rng(&mut seed));
            let ar: Vec<i16> = (0..MAX_SHAPE_LPC_ORDER).map(|_| rng(&mut seed) as i16).collect();
            let w = rng(&mut seed);
            // scalar reference: the loop of `quantizer_del_dec`, per state
            let mut ref_s = s_ar2.clone();
            let mut ref_nar = [0i32; 4];
            let mut ref_t1 = [0i32; 4];
            for l in 0..4 {
                let mut sl: Vec<i32> = ref_s.iter().map(|r| r[l]).collect();
                let mut tmp2 = smlawb(diff[l], sl[0], w);
                let mut tmp1 = smlawb(sl[0], sl[1].wrapping_sub(tmp2), w);
                sl[0] = tmp2;
                let mut n = (sorder >> 1) as i32;
                n = smlawb(n, tmp2, ar[0] as i32);
                let mut j = 2;
                while j < sorder {
                    tmp2 = smlawb(sl[j - 1], sl[j].wrapping_sub(tmp1), w);
                    sl[j - 1] = tmp1;
                    n = smlawb(n, tmp1, ar[j - 1] as i32);
                    tmp1 = smlawb(sl[j], sl[j + 1].wrapping_sub(tmp2), w);
                    sl[j] = tmp2;
                    n = smlawb(n, tmp2, ar[j] as i32);
                    j += 2;
                }
                sl[sorder - 1] = tmp1;
                n = smlawb(n, tmp1, ar[sorder - 1] as i32);
                for (r, v) in ref_s.iter_mut().zip(&sl) {
                    r[l] = *v;
                }
                ref_nar[l] = n;
                ref_t1[l] = tmp1;
            }
            let mut got_s = s_ar2.clone();
            let (n_ar, t1) =
                x4::warped_ar(&mut got_s, diff, &ar[..sorder], &x4::coef_vectors::<24>(&ar[..sorder]), sorder, w);
            assert_eq!((n_ar, t1), (ref_nar, ref_t1), "warped_ar trial {trial}");
            assert_eq!(got_s, ref_s, "warped_ar state, trial {trial}");
        }
    }
}
