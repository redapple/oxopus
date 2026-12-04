//! Noise shaping quantisation (fixed point): `float/wrappers_FLP.c`
//! (`silk_NSQ_wrapper_FLP`), `NSQ.c`, `NSQ_del_dec.c`, `NSQ.h`.

use super::flp::float2int;
use super::sigproc::smlabb;
use super::state::{EncCtrl, EncState, NsqState, MAX_SHAPE_LPC_ORDER, NSQ_LPC_BUF_LENGTH};
use crate::silk::{div32_varq, inverse32_varq, lpc_analysis_filter, rshift_round, sat16, smlawb, smulbb, smulwb, smulww, MAX_FRAME_LENGTH, MAX_LPC_ORDER, MAX_NB_SUBFR, MAX_SUB_FRAME_LENGTH};
use crate::silk_tables::{LTPSCALES_TABLE_Q14, QUANTIZATION_OFFSETS_Q10};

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
        p.ltp_scale_q14 = if st.indices.signal_type == 2 { LTPSCALES_TABLE_Q14[st.indices.ltp_scale_index as usize] as i32 } else { 0 };
        p
    }
}

/// `silk_NSQ_wrapper_FLP`: quantises `x` (frame, float) into `st.pulses` and
/// updates `st.nsq` (and `st.indices.seed` for the delayed-decision quantiser).
pub(crate) fn nsq_wrapper(st: &mut EncState, c: &EncCtrl, x: &[f32]) {
    let p = NsqParams::from_ctrl(st, c);
    let mut x16 = [0i16; MAX_FRAME_LENGTH];
    for i in 0..st.frame_length {
        x16[i] = float2int(x[i]) as i16;
    }
    let mut nsq = std::mem::replace(&mut st.nsq, NsqState::new());
    let mut pulses = [0i8; MAX_FRAME_LENGTH];
    if st.n_states_delayed_decision > 1 || st.warping_q16 > 0 {
        nsq_del_dec(st, &mut nsq, &x16, &mut pulses, &p);
    } else {
        nsq_plain(st, &mut nsq, &x16, &mut pulses, &p);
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
    let offset_q10 = QUANTIZATION_OFFSETS_Q10[(signal_type >> 1) as usize * 2 + st.indices.quant_offset_type as usize] as i32;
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
        scale_states(st, nsq, &x16[k * sub..], &mut x_sc_q10, &s_ltp, &mut s_ltp_q15, k, p, signal_type, None);
        quantizer(nsq, signal_type, &x_sc_q10, &mut pulses[k * sub..], st.ltp_mem_length + k * sub, &mut s_ltp_q15, a_q12, b_q14, ar, lag, hp, p.tilt_q14[k], p.lf_shp_q14[k], p.gains_q16[k], p.lambda_q10, offset_q10, sub, st.shaping_lpc_order, st.predict_lpc_order);
    }
    nsq.lag_prev = p.pitch_l[st.nb_subfr - 1];
    let (fl, lm) = (st.frame_length, st.ltp_mem_length);
    nsq.xq.copy_within(fl..fl + lm, 0);
    nsq.s_ltp_shp_q14.copy_within(fl..fl + lm, 0);
}

#[allow(clippy::too_many_arguments)]
fn quantizer(nsq: &mut NsqState, signal_type: i32, x_sc_q10: &[i32], pulses: &mut [i8], xq_off: usize, s_ltp_q15: &mut [i32], a_q12: &[i16], b_q14: &[i16], ar_shp_q13: &[i16], lag: i32, harm_packed_q14: i32, tilt_q14: i32, lf_shp_q14: i32, gain_q16: i32, lambda_q10: i32, offset_q10: i32, length: usize, shaping_order: usize, predict_order: usize) {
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
fn scale_states(st: &EncState, nsq: &mut NsqState, x16: &[i16], x_sc_q10: &mut [i32], s_ltp: &[i16], s_ltp_q15: &mut [i32], subfr: usize, p: &NsqParams, signal_type: i32, dd: Option<(&mut [DelDec], usize)>) {
    let lag = p.pitch_l[subfr];
    let g = p.gains_q16[subfr];
    let mut inv_gain_q31 = inverse32_varq(g.max(1), 47);
    let inv_gain_q26 = rshift_round(inv_gain_q31, 5);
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
        let delay = dd.as_ref().map_or(0, |d| d.1);
        if signal_type == TYPE_VOICED && nsq.rewhite_flag == 0 {
            let bi = nsq.s_ltp_buf_idx as usize;
            for v in &mut s_ltp_q15[bi - lag as usize - LTP_ORDER / 2..bi - delay] {
                *v = smulww(adj, *v);
            }
        }
        match dd {
            None => {
                nsq.s_lf_ar_shp_q14 = smulww(adj, nsq.s_lf_ar_shp_q14);
                nsq.s_diff_shp_q14 = smulww(adj, nsq.s_diff_shp_q14);
                for v in &mut nsq.s_lpc_q14[..NSQ_LPC_BUF_LENGTH] {
                    *v = smulww(adj, *v);
                }
                for v in &mut nsq.s_ar2_q14 {
                    *v = smulww(adj, *v);
                }
            }
            Some((states, _)) => {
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
    let offset_q10 = QUANTIZATION_OFFSETS_Q10[(signal_type >> 1) as usize * 2 + st.indices.quant_offset_type as usize] as i32;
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
                        nsq.xq[lm + base + i - delay] = sat16(rshift_round(smulww(w.xq_q14[last], p.gains_q16[1]), 14)) as i16;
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
        scale_states(st, nsq, &x16[k * sub..], &mut x_sc_q10, &s_ltp, &mut s_ltp_q15, k, p, signal_type, Some((&mut dd[..n_states], delay)));
        quantizer_del_dec(nsq, &mut dd[..n_states], signal_type, &x_sc_q10, pulses, k * sub, lm + k * sub, &mut s_ltp_q15, &mut delayed_gain_q10, a_q12, b_q14, ar, lag, hp, p.tilt_q14[k], p.lf_shp_q14[k], p.gains_q16[k], p.lambda_q10, offset_q10, sub, subfr, st.shaping_lpc_order, st.predict_lpc_order, st.warping_q16, &mut smpl_buf_idx, delay);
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
fn quantizer_del_dec(nsq: &mut NsqState, dd: &mut [DelDec], signal_type: i32, x_q10: &[i32], pulses: &mut [i8], p_off: usize, xq_off: usize, s_ltp_q15: &mut [i32], delayed_gain_q10: &mut [i32; DECISION_DELAY], a_q12: &[i16], b_q14: &[i16], ar_shp_q13: &[i16], lag: i32, harm_packed_q14: i32, tilt_q14: i32, lf_shp_q14: i32, gain_q16: i32, lambda_q10: i32, offset_q10: i32, length: usize, subfr: usize, shaping_order: usize, predict_order: usize, warping_q16: i32, smpl_buf_idx: &mut usize, delay: usize) {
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
