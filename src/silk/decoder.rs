//! SILK decoder (mono, SILK-only), a literal port of libopus' fixed-point
//! SILK decode path. Everything here is integer arithmetic, so the output
//! is bit-exact with libopus by construction (unlike the float CELT path,
//! no care about operation order is needed beyond mirroring the C macros).
//!
//! Not implemented: stereo, hybrid, packet loss concealment, comfort noise,
//! LBRR (in-band FEC) *decoding* (LBRR data is parsed and skipped, as libopus
//! does for normally received packets).

use crate::rangecoder::dec::RangeDecoder;
use crate::silk::tables::*;

pub(crate) const MAX_LPC_ORDER: usize = 16;
pub(crate) const MAX_NB_SUBFR: usize = 4;
pub(crate) const LTP_ORDER: usize = 5;
pub(crate) const MAX_FRAME_LENGTH: usize = 320;
pub(crate) const MAX_SUB_FRAME_LENGTH: usize = 80;
pub(crate) const SHELL_CODEC_FRAME_LENGTH: usize = 16;
pub(crate) const SILK_MAX_PULSES: i32 = 16;
pub(crate) const N_RATE_LEVELS: usize = 10;
pub(crate) const NLSF_QUANT_MAX_AMPLITUDE: i32 = 4;
pub(crate) const MAX_LPC_STABILIZE_ITERATIONS: i32 = 16;
pub(crate) const QUANT_LEVEL_ADJUST_Q10: i32 = 80;

pub(crate) const TYPE_NO_VOICE_ACTIVITY: i8 = 0;
pub(crate) const TYPE_VOICED: i8 = 2;

pub(crate) const CODE_INDEPENDENTLY: i32 = 0;
pub(crate) const CODE_INDEPENDENTLY_NO_LTP_SCALING: i32 = 1;
pub(crate) const CODE_CONDITIONALLY: i32 = 2;

// SILK_FIX_CONST values computed by libopus' macros (see tools/).
pub(crate) const A_LIMIT_Q24: i32 = 16773022; // 0.99975 in Q24
pub(crate) const MIN_INV_GAIN_Q30: i32 = 107374; // 1 / MAX_PREDICTION_POWER_GAIN in Q30
pub(crate) const CHIRP_0_999_Q16: i32 = 65470;
pub(crate) const NLSF_LEVEL_ADJ_Q10: i32 = 102;
pub(crate) const GAIN_OFFSET: i32 = 2090;
pub(crate) const GAIN_INV_SCALE_Q16: i32 = 1907825;

// ---------------------------------------------------------------------
// Fixed-point macros (silk/macros.h, SigProc_FIX.h; 64-bit variants)
// ---------------------------------------------------------------------

#[inline(always)]
pub(crate) fn smulwb(a: i32, b: i32) -> i32 {
    ((a as i64 * (b as i16) as i64) >> 16) as i32
}
#[inline(always)]
pub(crate) fn smlawb(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add(((b as i64 * (c as i16) as i64) >> 16) as i32)
}
#[inline(always)]
pub(crate) fn smulww(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 16) as i32
}
#[inline(always)]
pub(crate) fn smlaww(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add(((b as i64 * c as i64) >> 16) as i32)
}
#[inline(always)]
pub(crate) fn smulbb(a: i32, b: i32) -> i32 {
    (a as i16 as i32) * (b as i16 as i32)
}
#[inline(always)]
pub(crate) fn smmul(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 32) as i32
}
#[inline(always)]
pub(crate) fn rshift_round(a: i32, s: u32) -> i32 {
    if s == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (s - 1)).wrapping_add(1)) >> 1
    }
}
#[inline(always)]
pub(crate) fn rshift_round64(a: i64, s: u32) -> i64 {
    if s == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (s - 1)) + 1) >> 1
    }
}
#[inline(always)]
pub(crate) fn sat16(a: i32) -> i32 {
    a.clamp(-32768, 32767)
}
#[inline(always)]
pub(crate) fn lshift_sat32(a: i32, s: u32) -> i32 {
    a.clamp(i32::MIN >> s, i32::MAX >> s).wrapping_shl(s)
}
#[inline(always)]
pub(crate) fn clz32(x: i32) -> i32 {
    x.leading_zeros() as i32
}
#[inline(always)]
pub(crate) fn ror32(a: i32, rot: i32) -> i32 {
    let x = a as u32;
    if rot >= 0 {
        x.rotate_right(rot as u32) as i32
    } else {
        x.rotate_left((-rot) as u32) as i32
    }
}

/// silk_log2lin: approximation of 2^(x/128).
pub(crate) fn log2lin(in_log_q7: i32) -> i32 {
    if in_log_q7 < 0 {
        return 0;
    } else if in_log_q7 >= 3967 {
        return i32::MAX;
    }
    let mut out = 1i32 << (in_log_q7 >> 7);
    let frac_q7 = in_log_q7 & 0x7F;
    let t = smlawb(frac_q7, smulbb(frac_q7, 128 - frac_q7), -174);
    if in_log_q7 < 2048 {
        out = out.wrapping_add(out.wrapping_mul(t) >> 7);
    } else {
        out = out.wrapping_add((out >> 7).wrapping_mul(t));
    }
    out
}

/// (a << qres) / b, good approximation (silk_DIV32_varQ).
pub(crate) fn div32_varq(a32: i32, b32: i32, qres: i32) -> i32 {
    let a_headrm = clz32(a32.wrapping_abs()) - 1;
    let mut a32_nrm = a32.wrapping_shl(a_headrm as u32);
    let b_headrm = clz32(b32.wrapping_abs()) - 1;
    let b32_nrm = b32.wrapping_shl(b_headrm as u32);
    let b32_inv = (i32::MAX >> 2) / (b32_nrm >> 16);
    let mut result = smulwb(a32_nrm, b32_inv);
    a32_nrm = a32_nrm.wrapping_sub(smmul(b32_nrm, result).wrapping_shl(3));
    result = smlawb(result, a32_nrm, b32_inv);
    let lshift = 29 + a_headrm - b_headrm - qres;
    if lshift < 0 {
        lshift_sat32(result, (-lshift) as u32)
    } else if lshift < 32 {
        result >> lshift
    } else {
        0
    }
}

/// (1 << qres) / b, good approximation (silk_INVERSE32_varQ).
pub(crate) fn inverse32_varq(b32: i32, qres: i32) -> i32 {
    let b_headrm = clz32(b32.wrapping_abs()) - 1;
    let b32_nrm = b32.wrapping_shl(b_headrm as u32);
    let b32_inv = (i32::MAX >> 2) / (b32_nrm >> 16);
    let mut result = b32_inv.wrapping_shl(16);
    let err_q32 = ((1i32 << 29).wrapping_sub(smulwb(b32_nrm, b32_inv))).wrapping_shl(3);
    result = smlaww(result, err_q32, b32_inv);
    let lshift = 61 - b_headrm - qres;
    if lshift <= 0 {
        lshift_sat32(result, (-lshift) as u32)
    } else if lshift < 32 {
        result >> lshift
    } else {
        0
    }
}

// ---------------------------------------------------------------------
// NLSF codebooks
// ---------------------------------------------------------------------

pub(crate) struct NlsfCb {
    pub(crate) n_vectors: usize,
    pub(crate) order: usize,
    pub(crate) quant_step_size_q16: i32,
    pub(crate) inv_quant_step_size_q6: i16,
    pub(crate) cb1_nlsf_q8: &'static [u8],
    pub(crate) cb1_wght_q9: &'static [i16],
    pub(crate) cb1_icdf: &'static [u8],
    pub(crate) pred_q8: &'static [u8],
    pub(crate) ec_sel: &'static [u8],
    pub(crate) ec_icdf: &'static [u8],
    pub(crate) ec_rates_q5: &'static [u8],
    pub(crate) delta_min_q15: &'static [i16],
}

pub(crate) static CB_NB_MB: NlsfCb = NlsfCb {
    n_vectors: 32,
    order: 10,
    quant_step_size_q16: 11796,
    inv_quant_step_size_q6: 356,
    cb1_nlsf_q8: &NLSF_NB_MB_CB1_NLSF_Q8,
    cb1_wght_q9: &NLSF_NB_MB_CB1_WGHT_Q9,
    cb1_icdf: &NLSF_NB_MB_CB1_ICDF,
    pred_q8: &NLSF_NB_MB_PRED_Q8,
    ec_sel: &NLSF_NB_MB_EC_SEL,
    ec_icdf: &NLSF_NB_MB_EC_ICDF,
    ec_rates_q5: &NLSF_NB_MB_EC_RATES_Q5,
    delta_min_q15: &NLSF_NB_MB_DELTA_MIN_Q15,
};

pub(crate) static CB_WB: NlsfCb = NlsfCb {
    n_vectors: 32,
    order: 16,
    quant_step_size_q16: 9830,
    inv_quant_step_size_q6: 427,
    cb1_nlsf_q8: &NLSF_WB_CB1_NLSF_Q8,
    cb1_wght_q9: &NLSF_WB_CB1_WGHT_Q9,
    cb1_icdf: &NLSF_WB_CB1_ICDF,
    pred_q8: &NLSF_WB_PRED_Q8,
    ec_sel: &NLSF_WB_EC_SEL,
    ec_icdf: &NLSF_WB_EC_ICDF,
    ec_rates_q5: &NLSF_WB_EC_RATES_Q5,
    delta_min_q15: &NLSF_WB_DELTA_MIN_Q15,
};

/// silk_NLSF_unpack: entropy-table offsets and predictors for a first-stage index.
pub(crate) fn nlsf_unpack(
    ec_ix: &mut [i16; MAX_LPC_ORDER],
    pred_q8: &mut [u8; MAX_LPC_ORDER],
    cb: &NlsfCb,
    cb1: usize,
) {
    let order = cb.order;
    let sel = &cb.ec_sel[cb1 * order / 2..];
    let mut i = 0;
    while i < order {
        let entry = sel[i / 2] as i32;
        ec_ix[i] = (((entry >> 1) & 7) * (2 * NLSF_QUANT_MAX_AMPLITUDE + 1)) as i16;
        pred_q8[i] = cb.pred_q8[i + (entry as usize & 1) * (order - 1)];
        ec_ix[i + 1] = (((entry >> 5) & 7) * (2 * NLSF_QUANT_MAX_AMPLITUDE + 1)) as i16;
        pred_q8[i + 1] = cb.pred_q8[i + ((entry as usize >> 4) & 1) * (order - 1) + 1];
        i += 2;
    }
}

pub(crate) fn nlsf_stabilize(nlsf: &mut [i16], ndelta_min: &[i16], l: usize) {
    const MAX_LOOPS: usize = 20;
    let mut loops = 0;
    while loops < MAX_LOOPS {
        // Find smallest distance.
        let mut min_diff = nlsf[0] as i32 - ndelta_min[0] as i32;
        let mut idx = 0usize;
        for i in 1..l {
            let diff = nlsf[i] as i32 - (nlsf[i - 1] as i32 + ndelta_min[i] as i32);
            if diff < min_diff {
                min_diff = diff;
                idx = i;
            }
        }
        let diff = (1 << 15) - (nlsf[l - 1] as i32 + ndelta_min[l] as i32);
        if diff < min_diff {
            min_diff = diff;
            idx = l;
        }
        if min_diff >= 0 {
            return;
        }
        if idx == 0 {
            nlsf[0] = ndelta_min[0];
        } else if idx == l {
            nlsf[l - 1] = ((1 << 15) - ndelta_min[l] as i32) as i16;
        } else {
            let mut min_center = 0i32;
            for k in 0..idx {
                min_center += ndelta_min[k] as i32;
            }
            min_center += (ndelta_min[idx] as i32) >> 1;
            let mut max_center = 1i32 << 15;
            for k in (idx + 1..=l).rev() {
                max_center -= ndelta_min[k] as i32;
            }
            max_center -= (ndelta_min[idx] as i32) >> 1;
            let center = rshift_round(nlsf[idx - 1] as i32 + nlsf[idx] as i32, 1).clamp(min_center, max_center) as i16;
            nlsf[idx - 1] = center.wrapping_sub(ndelta_min[idx] >> 1);
            nlsf[idx] = nlsf[idx - 1].wrapping_add(ndelta_min[idx]);
        }
        loops += 1;
    }
    // Fallback: insertion sort and enforce the minimum distances.
    nlsf[..l].sort();
    nlsf[0] = nlsf[0].max(ndelta_min[0]);
    for i in 1..l {
        let lim = sat16(nlsf[i - 1] as i32 + ndelta_min[i] as i32);
        nlsf[i] = (nlsf[i] as i32).max(lim) as i16;
    }
    nlsf[l - 1] = (nlsf[l - 1] as i32).min((1 << 15) - ndelta_min[l] as i32) as i16;
    for i in (0..l - 1).rev() {
        nlsf[i] = (nlsf[i] as i32).min(nlsf[i + 1] as i32 - ndelta_min[i + 1] as i32) as i16;
    }
}

/// silk_NLSF_decode: quantisation indices -> NLSF vector (Q15).
pub(crate) fn nlsf_decode(nlsf_q15: &mut [i16; MAX_LPC_ORDER], indices: &[i8], cb: &NlsfCb) {
    let order = cb.order;
    let mut pred_q8 = [0u8; MAX_LPC_ORDER];
    let mut ec_ix = [0i16; MAX_LPC_ORDER];
    let mut res_q10 = [0i16; MAX_LPC_ORDER];
    let cb1 = indices[0] as usize;
    nlsf_unpack(&mut ec_ix, &mut pred_q8, cb, cb1);

    // Predictive residual dequantiser.
    let ind = &indices[1..];
    let mut out_q10: i32 = 0;
    for i in (0..order).rev() {
        let pred_q10 = smulbb(out_q10, pred_q8[i] as i32) >> 8;
        out_q10 = (ind[i] as i32) << 10;
        if out_q10 > 0 {
            out_q10 -= NLSF_LEVEL_ADJ_Q10;
        } else if out_q10 < 0 {
            out_q10 += NLSF_LEVEL_ADJ_Q10;
        }
        out_q10 = smlawb(pred_q10, out_q10, cb.quant_step_size_q16);
        res_q10[i] = out_q10 as i16;
    }

    let el = &cb.cb1_nlsf_q8[cb1 * order..];
    let wg = &cb.cb1_wght_q9[cb1 * order..];
    for i in 0..order {
        let t = (((res_q10[i] as i32) << 14) / wg[i] as i32).wrapping_add((el[i] as i32) << 7);
        nlsf_q15[i] = t.clamp(0, 32767) as i16;
    }
    nlsf_stabilize(nlsf_q15, cb.delta_min_q15, order);
}

// ---------------------------------------------------------------------
// NLSF -> LPC
// ---------------------------------------------------------------------

pub(crate) fn bwexpander_32(ar: &mut [i32], d: usize, mut chirp_q16: i32) {
    let chirp_minus_one = chirp_q16.wrapping_sub(65536);
    for a in ar.iter_mut().take(d - 1) {
        *a = smulww(chirp_q16, *a);
        chirp_q16 = chirp_q16.wrapping_add(rshift_round(chirp_q16.wrapping_mul(chirp_minus_one), 16));
    }
    ar[d - 1] = smulww(chirp_q16, ar[d - 1]);
}

#[allow(dead_code)]
fn bwexpander(ar: &mut [i16], d: usize, mut chirp_q16: i32) {
    let chirp_minus_one = chirp_q16.wrapping_sub(65536);
    for a in ar.iter_mut().take(d - 1) {
        *a = rshift_round(chirp_q16.wrapping_mul(*a as i32), 16) as i16;
        chirp_q16 = chirp_q16.wrapping_add(rshift_round(chirp_q16.wrapping_mul(chirp_minus_one), 16));
    }
    ar[d - 1] = rshift_round(chirp_q16.wrapping_mul(ar[d - 1] as i32), 16) as i16;
}

fn lpc_fit(a_qout: &mut [i16], a_qin: &mut [i32], qout: u32, qin: u32, d: usize) {
    let mut idx = 0usize;
    let mut i = 0;
    while i < 10 {
        let mut maxabs = 0i32;
        for k in 0..d {
            let absval = a_qin[k].wrapping_abs();
            if absval > maxabs {
                maxabs = absval;
                idx = k;
            }
        }
        maxabs = rshift_round(maxabs, qin - qout);
        if maxabs > i16::MAX as i32 {
            maxabs = maxabs.min(163838);
            let num = (maxabs - i16::MAX as i32).wrapping_shl(14);
            let den = maxabs.wrapping_mul(idx as i32 + 1) >> 2;
            let chirp = CHIRP_0_999_Q16 - num / den;
            bwexpander_32(a_qin, d, chirp);
        } else {
            break;
        }
        i += 1;
    }
    if i == 10 {
        for k in 0..d {
            a_qout[k] = sat16(rshift_round(a_qin[k], qin - qout)) as i16;
            a_qin[k] = (a_qout[k] as i32) << (qin - qout);
        }
    } else {
        for k in 0..d {
            a_qout[k] = rshift_round(a_qin[k], qin - qout) as i16;
        }
    }
}

/// Inverse prediction gain (Q30), 0 if the filter is unstable.
pub(crate) fn lpc_inverse_pred_gain(a_q12: &[i16], order: usize) -> i32 {
    const QA: u32 = 24;
    let mut a_qa = [0i32; MAX_LPC_ORDER];
    let mut dc_resp = 0i32;
    for k in 0..order {
        dc_resp += a_q12[k] as i32;
        a_qa[k] = (a_q12[k] as i32) << (QA - 12);
    }
    if dc_resp >= 4096 {
        return 0;
    }
    let mul32_frac_q31 = |a: i32, b: i32| rshift_round64(a as i64 * b as i64, 31) as i32;
    let mut inv_gain_q30: i32 = 1 << 30;
    let mut k = order - 1;
    while k > 0 {
        if a_qa[k] > A_LIMIT_Q24 || a_qa[k] < -A_LIMIT_Q24 {
            return 0;
        }
        let rc_q31 = -(a_qa[k].wrapping_shl(31 - QA));
        let rc_mult1_q30 = (1i32 << 30).wrapping_sub(smmul(rc_q31, rc_q31));
        inv_gain_q30 = smmul(inv_gain_q30, rc_mult1_q30).wrapping_shl(2);
        if inv_gain_q30 < MIN_INV_GAIN_Q30 {
            return 0;
        }
        let mult2q = 32 - clz32(rc_mult1_q30.wrapping_abs());
        let rc_mult2 = inverse32_varq(rc_mult1_q30, mult2q + 30);
        for n in 0..(k + 1) >> 1 {
            let tmp1 = a_qa[n];
            let tmp2 = a_qa[k - n - 1];
            let t = tmp1.saturating_sub(mul32_frac_q31(tmp2, rc_q31));
            let tmp64 = rshift_round64(t as i64 * rc_mult2 as i64, mult2q as u32);
            if tmp64 > i32::MAX as i64 || tmp64 < i32::MIN as i64 {
                return 0;
            }
            a_qa[n] = tmp64 as i32;
            let t = tmp2.saturating_sub(mul32_frac_q31(tmp1, rc_q31));
            let tmp64 = rshift_round64(t as i64 * rc_mult2 as i64, mult2q as u32);
            if tmp64 > i32::MAX as i64 || tmp64 < i32::MIN as i64 {
                return 0;
            }
            a_qa[k - n - 1] = tmp64 as i32;
        }
        k -= 1;
    }
    if a_qa[k] > A_LIMIT_Q24 || a_qa[k] < -A_LIMIT_Q24 {
        return 0;
    }
    let rc_q31 = -(a_qa[0].wrapping_shl(31 - QA));
    let rc_mult1_q30 = (1i32 << 30).wrapping_sub(smmul(rc_q31, rc_q31));
    inv_gain_q30 = smmul(inv_gain_q30, rc_mult1_q30).wrapping_shl(2);
    if inv_gain_q30 < MIN_INV_GAIN_Q30 {
        return 0;
    }
    inv_gain_q30
}

fn nlsf2a_find_poly(out: &mut [i32], clsf: &[i32], stride_off: usize, dd: usize) {
    const QA: u32 = 16;
    // clsf accessed as cLSF[stride_off + 2*k]
    out[0] = 1 << QA;
    out[1] = -clsf[stride_off];
    for k in 1..dd {
        let ftmp = clsf[stride_off + 2 * k];
        out[k + 1] = out[k - 1].wrapping_shl(1).wrapping_sub(rshift_round64(ftmp as i64 * out[k] as i64, QA) as i32);
        for n in (2..=k).rev() {
            out[n] = out[n]
                .wrapping_add(out[n - 2])
                .wrapping_sub(rshift_round64(ftmp as i64 * out[n - 1] as i64, QA) as i32);
        }
        out[1] = out[1].wrapping_sub(ftmp);
    }
}

/// silk_NLSF2A: NLSF (Q15) -> monic whitening filter coefficients (Q12).
pub(crate) fn nlsf2a(a_q12: &mut [i16], nlsf: &[i16], d: usize) {
    const QA: u32 = 16;
    static ORDERING16: [u8; 16] = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];
    static ORDERING10: [u8; 10] = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];
    let ordering: &[u8] = if d == 16 { &ORDERING16 } else { &ORDERING10 };
    let mut cos_lsf_qa = [0i32; MAX_LPC_ORDER];
    for k in 0..d {
        let f_int = (nlsf[k] as i32) >> (15 - 7);
        let f_frac = nlsf[k] as i32 - (f_int << (15 - 7));
        let cos_val = LSF_COS_TAB_Q12[f_int as usize] as i32;
        let delta = LSF_COS_TAB_Q12[f_int as usize + 1] as i32 - cos_val;
        cos_lsf_qa[ordering[k] as usize] = rshift_round((cos_val << 8) + delta * f_frac, 20 - QA);
    }
    let dd = d >> 1;
    let mut p = [0i32; MAX_LPC_ORDER / 2 + 1];
    let mut q = [0i32; MAX_LPC_ORDER / 2 + 1];
    nlsf2a_find_poly(&mut p, &cos_lsf_qa, 0, dd);
    nlsf2a_find_poly(&mut q, &cos_lsf_qa, 1, dd);
    let mut a32_qa1 = [0i32; MAX_LPC_ORDER];
    for k in 0..dd {
        let ptmp = p[k + 1].wrapping_add(p[k]);
        let qtmp = q[k + 1].wrapping_sub(q[k]);
        a32_qa1[k] = (-qtmp).wrapping_sub(ptmp);
        a32_qa1[d - k - 1] = qtmp.wrapping_sub(ptmp);
    }
    lpc_fit(a_q12, &mut a32_qa1, 12, QA + 1, d);
    let mut i = 0;
    while i < MAX_LPC_STABILIZE_ITERATIONS && lpc_inverse_pred_gain(a_q12, d) == 0 {
        bwexpander_32(&mut a32_qa1, d, 65536 - (2i32 << i));
        for k in 0..d {
            a_q12[k] = rshift_round(a32_qa1[k], QA + 1 - 12) as i16;
        }
        i += 1;
    }
}

/// Sum of eight 16x16-bit products (wrapping), the inner product of the
/// polyphase interpolation filter.
#[inline(always)]
fn fir8(b: &[i16; 8], c: &[i16; 8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let x = _mm_loadu_si128(b.as_ptr() as *const __m128i);
        let y = _mm_loadu_si128(c.as_ptr() as *const __m128i);
        let m = _mm_madd_epi16(x, y);
        let m = _mm_add_epi32(m, _mm_shuffle_epi32(m, 0b01_00_11_10));
        let m = _mm_add_epi32(m, _mm_shuffle_epi32(m, 0b10_11_00_01));
        _mm_cvtsi128_si32(m)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut r = 0i32;
        for k in 0..8 {
            r = r.wrapping_add(smulbb(b[k] as i32, c[k] as i32));
        }
        r
    }
}

/// Eight polyphase FIR outputs per iteration (as long as 8 more fit before
/// `max_index_q16`); returns (outputs written, next index). Integer-exact.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fir_batch_avx2(
    buf: &[i16],
    coefs: &[[i16; 8]; 12],
    inv: i32,
    max_index_q16: i32,
    out: &mut [i16],
) -> (usize, i32) {
    use std::arch::x86_64::*;
    let mut idx = 0i32;
    let mut w = 0usize;
    let bp = buf.as_ptr();
    let cp = coefs.as_ptr() as *const i16;
    let one = _mm256_set1_epi32(1);
    while idx + 7 * inv < max_index_q16 && w + 8 <= out.len() {
        let mut m = [_mm256_setzero_si256(); 4];
        for (k, mk) in m.iter_mut().enumerate() {
            let i0 = idx + (2 * k as i32) * inv;
            let i1 = i0 + inv;
            let t0 = smulwb(i0 & 0xFFFF, 12) as usize;
            let t1 = smulwb(i1 & 0xFFFF, 12) as usize;
            let x = _mm256_loadu2_m128i(
                bp.add((i1 >> 16) as usize) as *const __m128i,
                bp.add((i0 >> 16) as usize) as *const __m128i,
            );
            let c = _mm256_loadu2_m128i(cp.add(8 * t1) as *const __m128i, cp.add(8 * t0) as *const __m128i);
            *mk = _mm256_madd_epi16(x, c);
        }
        // lanes: m[k] = [o(2k) partials | o(2k+1) partials]
        let h01 = _mm256_hadd_epi32(m[0], m[1]);
        let h23 = _mm256_hadd_epi32(m[2], m[3]);
        let h = _mm256_hadd_epi32(h01, h23); // [o0 o2 o4 o6 | o1 o3 o5 o7]
                                             // rshift_round(r, 15) = ((r >> 14) + 1) >> 1, then saturate to i16
        let r = _mm256_srai_epi32(_mm256_add_epi32(_mm256_srai_epi32(h, 14), one), 1);
        let lo = _mm256_castsi256_si128(r);
        let hi = _mm256_extracti128_si256(r, 1);
        let p = _mm_packs_epi32(lo, hi); // o0 o2 o4 o6 o1 o3 o5 o7
        let p = _mm_shuffle_epi8(p, _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
        _mm_storeu_si128(out.as_mut_ptr().add(w) as *mut __m128i, p);
        w += 8;
        idx = idx.wrapping_add(8 * inv);
    }
    (w, idx)
}

/// `fir_batch_avx2` in NEON: eight outputs per iteration, each the eight-tap dot product as
/// `SMULL` + `SMLAL` into four partial sums, four outputs reduced by `ADDP` into one vector.
/// Integer-exact (wrapping, as the scalar sum).
#[cfg(target_arch = "aarch64")]
fn fir_batch_neon(buf: &[i16], coefs: &[[i16; 8]; 12], inv: i32, max_index_q16: i32, out: &mut [i16]) -> (usize, i32) {
    use std::arch::aarch64::*;
    let mut idx = 0i32;
    let mut w = 0usize;
    // SAFETY: NEON is baseline. The loop condition keeps the last index
    // `(idx + 7 * inv) >> 16` below `max_index_q16 >> 16 = 2 * n_in`, and `buf` holds
    // `2 * n_in + 8` samples, so each 8-sample load is in bounds; `out` has room for 8 more.
    unsafe {
        let bp = buf.as_ptr();
        while idx + 7 * inv < max_index_q16 && w + 8 <= out.len() {
            let mut h = [vdupq_n_s32(0); 2];
            for (g, hg) in h.iter_mut().enumerate() {
                let mut m = [vdupq_n_s32(0); 4];
                for (k, mk) in m.iter_mut().enumerate() {
                    let i0 = idx.wrapping_add((4 * g + k) as i32 * inv);
                    let t = smulwb(i0 & 0xFFFF, 12) as usize;
                    let x = vld1q_s16(bp.add((i0 >> 16) as usize));
                    let c = vld1q_s16(coefs.get_unchecked(t).as_ptr());
                    *mk = vmlal_high_s16(vmull_s16(vget_low_s16(x), vget_low_s16(c)), x, c);
                }
                *hg = vpaddq_s32(vpaddq_s32(m[0], m[1]), vpaddq_s32(m[2], m[3]));
            }
            // rshift_round(r, 15) = ((r >> 14) + 1) >> 1, then saturate to i16
            let one = vdupq_n_s32(1);
            let r0 = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<14>(h[0]), one));
            let r1 = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<14>(h[1]), one));
            vst1q_s16(out.as_mut_ptr().add(w), vcombine_s16(vqmovn_s32(r0), vqmovn_s32(r1)));
            w += 8;
            idx = idx.wrapping_add(8 * inv);
        }
    }
    (w, idx)
}

// ---------------------------------------------------------------------
// Resampler (silk_resampler: 8/12/16 kHz -> 48 kHz, IIR_FIR)
// ---------------------------------------------------------------------

const RESAMPLER_ORDER_FIR_12: usize = 8;

#[derive(Clone)]
pub(crate) struct Resampler {
    /// Polyphase FIR taps per table index, ordered to match 8 consecutive
    /// input samples: [f0[0..4], f1[3..0]] with f1 = row 11 - index.
    coefs: [[i16; 8]; 12],
    buf: [i16; 2 * 160 + RESAMPLER_ORDER_FIR_12],
    s_iir: [i32; 6],
    s_fir: [i16; RESAMPLER_ORDER_FIR_12],
    delay_buf: [i16; 96],
    batch_size: usize,
    inv_ratio_q16: i32,
    fs_in_khz: usize,
    fs_out_khz: usize,
    input_delay: usize,
}

/// `up2_step` over a block, the six recurrences as SIMD lanes. The even and odd allpass
/// cascades of a channel are independent and each stage's state depends only on its own previous
/// value, so the three stages of both phases (and of the second channel, for `b`) run as 64-bit
/// lanes in one cascade: `(y * c) >> 16` is a signed 32 x 32 -> 64-bit multiply (`vpmuldq`) and a
/// logical shift (only bits 16..47 are used, so the sign fill does not matter); all additions
/// are 32-bit wrapping adds on the low halves.
///
/// Writes `2 * xa.len()` samples (even, odd) to `da` and likewise to `db`. Without `b` the second
/// pair of lanes repeats the first one's work and `xb`/`db` are ignored.
///
/// # Safety
/// AVX2 must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn up2_block_avx2(
    sa: &mut [i32; 6],
    mut sb: Option<&mut [i32; 6]>,
    xa: &[i16],
    xb: &[i16],
    da: &mut [i16],
    db: &mut [i16],
) {
    use std::arch::x86_64::*;
    let n = xa.len();
    assert!(da.len() >= 2 * n);
    if sb.is_some() {
        assert!(xb.len() >= n && db.len() >= 2 * n);
    }
    // Lanes: [a even, a odd, b even, b odd].
    let (b0, b1, b2, b3, b4, b5) = match &sb {
        Some(b) => (b[0], b[1], b[2], b[3], b[4], b[5]),
        None => (sa[0], sa[1], sa[2], sa[3], sa[4], sa[5]),
    };
    let lane = |e: i32, o: i32, e2: i32, o2: i32| _mm256_set_epi64x(o2 as i64, e2 as i64, o as i64, e as i64);
    let mut s0 = lane(sa[0], sa[3], b0, b3);
    let mut s1 = lane(sa[1], sa[4], b1, b4);
    let mut s2 = lane(sa[2], sa[5], b2, b5);
    const C0: [i64; 3] = [1746, 14986, 39083 - 65536];
    const C1: [i64; 3] = [6854, 25769, 55542 - 65536];
    let k0 = _mm256_set_epi64x(C1[0], C0[0], C1[0], C0[0]);
    let k1 = _mm256_set_epi64x(C1[1], C0[1], C1[1], C0[1]);
    let k2 = _mm256_set_epi64x(C1[2], C0[2], C1[2], C0[2]);
    let mulwb = |y: __m256i, k: __m256i| _mm256_srli_epi64(_mm256_mul_epi32(y, k), 16);
    let one = _mm256_set1_epi32(1);
    for i in 0..n {
        let ia = (*xa.get_unchecked(i) as i64) << 10;
        let ib = if sb.is_some() { (*xb.get_unchecked(i) as i64) << 10 } else { ia };
        let inp = _mm256_set_epi64x(ib, ib, ia, ia);
        let y = _mm256_sub_epi32(inp, s0);
        let xx = mulwb(y, k0);
        let out1 = _mm256_add_epi32(s0, xx);
        s0 = _mm256_add_epi32(inp, xx);
        let y = _mm256_sub_epi32(out1, s1);
        let xx = mulwb(y, k1);
        let out2 = _mm256_add_epi32(s1, xx);
        s1 = _mm256_add_epi32(out1, xx);
        let y = _mm256_sub_epi32(out2, s2);
        let xx = _mm256_add_epi32(y, mulwb(y, k2)); // smlawb(y, y, C)
        let res = _mm256_add_epi32(s2, xx);
        s2 = _mm256_add_epi32(out2, xx);
        // sat16(rshift_round(res, 10)): ((res >> 9) + 1) >> 1, then the saturating pack.
        let r = _mm256_srai_epi32(_mm256_add_epi32(_mm256_srai_epi32(res, 9), one), 1);
        let g = _mm256_permutevar8x32_epi32(r, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
        let p = _mm_packs_epi32(_mm256_castsi256_si128(g), _mm256_castsi256_si128(g));
        let w = _mm_cvtsi128_si64(p);
        (da.as_mut_ptr().add(2 * i) as *mut i32).write_unaligned(w as i32);
        if sb.is_some() {
            (db.as_mut_ptr().add(2 * i) as *mut i32).write_unaligned((w >> 32) as i32);
        }
    }
    for (v, o) in [(s0, 0usize), (s1, 1), (s2, 2)] {
        let mut t = [0i64; 4];
        _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, v);
        sa[o] = t[0] as i32;
        sa[o + 3] = t[1] as i32;
        if let Some(b) = sb.as_deref_mut() {
            b[o] = t[2] as i32;
            b[o + 3] = t[3] as i32;
        }
    }
}

impl Resampler {
    pub(crate) fn new(fs_in_hz: i32, fs_out_hz: i32) -> Self {
        // delay_matrix_dec[in][48 kHz]: 8 -> 0, 12 -> 4, 16 -> 7
        let input_delay = match fs_in_hz {
            8000 => 0,
            12000 => 4,
            _ => 7,
        };
        let up2x = 1;
        let mut inv = ((fs_in_hz << (14 + up2x)) / fs_out_hz) << 2;
        while smulww(inv, fs_out_hz) < (fs_in_hz << up2x) {
            inv += 1;
        }
        let mut coefs = [[0i16; 8]; 12];
        for (t, c) in coefs.iter_mut().enumerate() {
            let f0 = &RESAMPLER_FRAC_FIR_12[4 * t..4 * t + 4];
            let f1 = &RESAMPLER_FRAC_FIR_12[4 * (11 - t)..4 * (11 - t) + 4];
            *c = [f0[0], f0[1], f0[2], f0[3], f1[3], f1[2], f1[1], f1[0]];
        }
        Resampler {
            coefs,
            buf: [0; 2 * 160 + RESAMPLER_ORDER_FIR_12],
            s_iir: [0; 6],
            s_fir: [0; RESAMPLER_ORDER_FIR_12],
            delay_buf: [0; 96],
            batch_size: (fs_in_hz / 1000 * 10) as usize,
            inv_ratio_q16: inv,
            fs_in_khz: (fs_in_hz / 1000) as usize,
            fs_out_khz: (fs_out_hz / 1000) as usize,
            input_delay,
        }
    }

    /// One input sample of silk_resampler_private_up2_HQ.
    #[inline(always)]
    fn up2_step(s: &mut [i32; 6], x: i16) -> (i16, i16) {
        const C0: [i32; 3] = [1746, 14986, 39083 - 65536];
        const C1: [i32; 3] = [6854, 25769, 55542 - 65536];
        let in32 = (x as i32) << 10;

        let mut y = in32.wrapping_sub(s[0]);
        let mut xx = smulwb(y, C0[0]);
        let out1 = s[0].wrapping_add(xx);
        s[0] = in32.wrapping_add(xx);

        y = out1.wrapping_sub(s[1]);
        xx = smulwb(y, C0[1]);
        let out2 = s[1].wrapping_add(xx);
        s[1] = out1.wrapping_add(xx);

        y = out2.wrapping_sub(s[2]);
        xx = smlawb(y, y, C0[2]);
        let even = s[2].wrapping_add(xx);
        s[2] = out2.wrapping_add(xx);

        y = in32.wrapping_sub(s[3]);
        xx = smulwb(y, C1[0]);
        let out1 = s[3].wrapping_add(xx);
        s[3] = in32.wrapping_add(xx);

        y = out1.wrapping_sub(s[4]);
        xx = smulwb(y, C1[1]);
        let out2 = s[4].wrapping_add(xx);
        s[4] = out1.wrapping_add(xx);

        y = out2.wrapping_sub(s[5]);
        xx = smlawb(y, y, C1[2]);
        let odd = s[5].wrapping_add(xx);
        s[5] = out2.wrapping_add(xx);
        (sat16(rshift_round(even, 10)) as i16, sat16(rshift_round(odd, 10)) as i16)
    }

    /// Polyphase FIR over one batch of 2x-upsampled samples in `buf`
    /// (8 history samples first); returns the number of outputs.
    fn fir(coefs: &[[i16; 8]; 12], inv: i32, buf: &[i16], n_in: usize, out: &mut [i16]) -> usize {
        let max_index_q16 = (n_in as i32) << (16 + 1);
        let mut index_q16 = 0i32;
        let mut written = 0usize;
        #[cfg(target_arch = "x86_64")]
        if crate::arch::cpu::avx2() {
            // SAFETY: AVX2 checked; all buffer reads stay within `buf`.
            let (w, idx) = unsafe { fir_batch_avx2(buf, coefs, inv, max_index_q16, out) };
            written = w;
            index_q16 = idx;
        }
        #[cfg(target_arch = "aarch64")]
        if crate::arch::cpu::neon() {
            let (w, idx) = fir_batch_neon(buf, coefs, inv, max_index_q16, out);
            written = w;
            index_q16 = idx;
        }
        while index_q16 < max_index_q16 {
            let table_index = smulwb(index_q16 & 0xFFFF, 12) as usize;
            let b: &[i16; 8] = buf[(index_q16 >> 16) as usize..][..8].try_into().unwrap();
            let r = fir8(b, &coefs[table_index]);
            out[written] = sat16(rshift_round(r, 15)) as i16;
            written += 1;
            index_q16 = index_q16.wrapping_add(inv);
        }
        written
    }

    /// silk_resampler_private_IIR_FIR; returns the number of samples written.
    fn iir_fir(&mut self, out: &mut [i16], inp: &[i16]) -> usize {
        const F: usize = RESAMPLER_ORDER_FIR_12;
        let buf = &mut self.buf;
        buf[..F].copy_from_slice(&self.s_fir);
        let mut written = 0usize;
        let mut pos = 0usize;
        loop {
            let n_in = (inp.len() - pos).min(self.batch_size);
            #[cfg(target_arch = "x86_64")]
            if crate::arch::cpu::avx2() {
                // SAFETY: AVX2 was just detected.
                unsafe {
                    up2_block_avx2(
                        &mut self.s_iir,
                        None,
                        &inp[pos..pos + n_in],
                        &[],
                        &mut buf[F..F + 2 * n_in],
                        &mut [],
                    )
                };
            } else {
                for (k, &x) in inp[pos..pos + n_in].iter().enumerate() {
                    let (e, o) = Self::up2_step(&mut self.s_iir, x);
                    buf[F + 2 * k] = e;
                    buf[F + 2 * k + 1] = o;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for (k, &x) in inp[pos..pos + n_in].iter().enumerate() {
                let (e, o) = Self::up2_step(&mut self.s_iir, x);
                buf[F + 2 * k] = e;
                buf[F + 2 * k + 1] = o;
            }
            written += Self::fir(&self.coefs, self.inv_ratio_q16, &buf[..], n_in, &mut out[written..]);
            pos += n_in;
            buf.copy_within(n_in * 2..n_in * 2 + F, 0);
            if pos >= inp.len() {
                break;
            }
        }
        self.s_fir.copy_from_slice(&buf[..F]);
        written
    }

    /// `iir_fir` on two resamplers with identical settings (the two stereo
    /// channels), interleaving their serial IIR recurrences.
    fn iir_fir_pair(
        a: &mut Self,
        b: &mut Self,
        out_a: &mut [i16],
        out_b: &mut [i16],
        in_a: &[i16],
        in_b: &[i16],
    ) -> usize {
        const F: usize = RESAMPLER_ORDER_FIR_12;
        a.buf[..F].copy_from_slice(&a.s_fir);
        b.buf[..F].copy_from_slice(&b.s_fir);
        let mut written = 0usize;
        let mut pos = 0usize;
        loop {
            let n_in = (in_a.len() - pos).min(a.batch_size);
            #[cfg(target_arch = "x86_64")]
            let done = if crate::arch::cpu::avx2() {
                // SAFETY: AVX2 was just detected.
                unsafe {
                    up2_block_avx2(
                        &mut a.s_iir,
                        Some(&mut b.s_iir),
                        &in_a[pos..pos + n_in],
                        &in_b[pos..pos + n_in],
                        &mut a.buf[F..F + 2 * n_in],
                        &mut b.buf[F..F + 2 * n_in],
                    )
                };
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done = false;
            if !done {
                for k in 0..n_in {
                    let (e0, o0) = Self::up2_step(&mut a.s_iir, in_a[pos + k]);
                    let (e1, o1) = Self::up2_step(&mut b.s_iir, in_b[pos + k]);
                    a.buf[F + 2 * k] = e0;
                    a.buf[F + 2 * k + 1] = o0;
                    b.buf[F + 2 * k] = e1;
                    b.buf[F + 2 * k + 1] = o1;
                }
            }
            let w = Self::fir(&a.coefs, a.inv_ratio_q16, &a.buf[..], n_in, &mut out_a[written..]);
            Self::fir(&b.coefs, b.inv_ratio_q16, &b.buf[..], n_in, &mut out_b[written..]);
            written += w;
            pos += n_in;
            a.buf.copy_within(n_in * 2..n_in * 2 + F, 0);
            b.buf.copy_within(n_in * 2..n_in * 2 + F, 0);
            if pos >= in_a.len() {
                break;
            }
        }
        a.s_fir.copy_from_slice(&a.buf[..F]);
        b.s_fir.copy_from_slice(&b.buf[..F]);
        written
    }

    /// silk_resampler: `inp` has `len` samples; returns output sample count.
    pub(crate) fn process(&mut self, out: &mut [i16], inp: &[i16]) -> usize {
        let n_samples = self.fs_in_khz - self.input_delay;
        let d = self.input_delay;
        self.delay_buf[d..d + n_samples].copy_from_slice(&inp[..n_samples]);
        let db = self.delay_buf;
        let n0 = self.iir_fir(out, &db[..self.fs_in_khz]);
        let n1 = self.iir_fir(&mut out[self.fs_out_khz..], &inp[n_samples..inp.len() - d]);
        debug_assert_eq!(n0, self.fs_out_khz);
        self.delay_buf[..d].copy_from_slice(&inp[inp.len() - d..]);
        n0 + n1
    }

    /// `process` for both stereo channels at once (same rates).
    fn process_pair(
        a: &mut Self,
        b: &mut Self,
        out_a: &mut [i16],
        out_b: &mut [i16],
        in_a: &[i16],
        in_b: &[i16],
    ) -> usize {
        let n_samples = a.fs_in_khz - a.input_delay;
        let d = a.input_delay;
        a.delay_buf[d..d + n_samples].copy_from_slice(&in_a[..n_samples]);
        b.delay_buf[d..d + n_samples].copy_from_slice(&in_b[..n_samples]);
        let (da, db) = (a.delay_buf, b.delay_buf);
        let k = a.fs_in_khz;
        let n0 = Self::iir_fir_pair(a, b, out_a, out_b, &da[..k], &db[..k]);
        let fo = a.fs_out_khz;
        let n1 = Self::iir_fir_pair(
            a,
            b,
            &mut out_a[fo..],
            &mut out_b[fo..],
            &in_a[n_samples..in_a.len() - d],
            &in_b[n_samples..in_b.len() - d],
        );
        a.delay_buf[..d].copy_from_slice(&in_a[in_a.len() - d..]);
        b.delay_buf[..d].copy_from_slice(&in_b[in_b.len() - d..]);
        n0 + n1
    }
}

/// NLSF codebook for an internal rate (shared with the encoder).
pub(crate) fn nlsf_cb(fs_khz: usize) -> &'static NlsfCb {
    if fs_khz == 16 {
        &CB_WB
    } else {
        &CB_NB_MB
    }
}

/// Pitch contour iCDF for an internal rate and subframe count.
pub(crate) fn pitch_contour_icdf(fs_khz: usize, nb_subfr: usize) -> &'static [u8] {
    match (fs_khz == 8, nb_subfr == MAX_NB_SUBFR) {
        (true, true) => &PITCH_CONTOUR_NB_ICDF,
        (true, false) => &PITCH_CONTOUR_10MS_NB_ICDF,
        (false, true) => &PITCH_CONTOUR_ICDF,
        (false, false) => &PITCH_CONTOUR_10MS_ICDF,
    }
}

/// iCDF of the low bits of an absolute pitch lag.
pub(crate) fn pitch_low_bits_icdf(fs_khz: usize) -> &'static [u8] {
    match fs_khz {
        16 => &UNIFORM8_ICDF,
        12 => &UNIFORM6_ICDF,
        _ => &UNIFORM4_ICDF,
    }
}

// ---------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Indices {
    pub(crate) gains: [i8; MAX_NB_SUBFR],
    pub(crate) ltp_index: [i8; MAX_NB_SUBFR],
    pub(crate) nlsf: [i8; MAX_LPC_ORDER + 1],
    pub(crate) lag_index: i16,
    pub(crate) contour_index: i8,
    pub(crate) signal_type: i8,
    pub(crate) quant_offset_type: i8,
    pub(crate) nlsf_interp_coef_q2: i8,
    pub(crate) per_index: i8,
    pub(crate) ltp_scale_index: i8,
    pub(crate) seed: i8,
}

struct Ctrl {
    pitch_l: [i32; MAX_NB_SUBFR],
    gains_q16: [i32; MAX_NB_SUBFR],
    pred_coef_q12: [[i16; MAX_LPC_ORDER]; 2],
    ltp_coef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    ltp_scale_q14: i32,
}

/// Errors of the SILK decoder.
#[derive(Debug)]
pub enum SilkError {
    /// The payload does not decode (bad indices or range coder state).
    Corrupt,
}

/// Per-channel SILK state (`silk_decoder_state`).
pub(crate) struct ChannelState {
    // reset state
    pub(crate) prev_gain_q16: i32,
    pub(crate) exc_q14: [i32; MAX_FRAME_LENGTH],
    pub(crate) slpc_q14_buf: [i32; MAX_LPC_ORDER],
    pub(crate) out_buf: [i16; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH],
    pub(crate) lag_prev: i32,
    pub(crate) last_gain_index: i8,
    pub(crate) fs_khz: usize,
    pub(crate) nb_subfr: usize,
    pub(crate) frame_length: usize,
    pub(crate) subfr_length: usize,
    pub(crate) ltp_mem_length: usize,
    pub(crate) lpc_order: usize,
    pub(crate) prev_nlsf_q15: [i16; MAX_LPC_ORDER],
    pub(crate) first_frame_after_reset: bool,
    pub(crate) n_frames_decoded: usize,
    pub(crate) n_frames_per_packet: usize,
    pub(crate) ec_prev_signal_type: i8,
    pub(crate) ec_prev_lag_index: i16,
    pub(crate) vad_flags: [bool; 3],
    pub(crate) lbrr_flag: bool,
    pub(crate) lbrr_flags: [bool; 3],
    resampler: Option<Resampler>,
    pub(crate) indices: Indices,
    pub(crate) prev_signal_type: i8,
    // scratch for LTP
    pub(crate) s_ltp: [i16; MAX_FRAME_LENGTH],
    pub(crate) s_ltp_q15: [i32; 2 * MAX_FRAME_LENGTH],
}

impl Default for ChannelState {
    fn default() -> Self {
        Self::new()
    }
}

impl ChannelState {
    pub fn new() -> Self {
        ChannelState {
            prev_gain_q16: 65536,
            exc_q14: [0; MAX_FRAME_LENGTH],
            slpc_q14_buf: [0; MAX_LPC_ORDER],
            out_buf: [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH],
            lag_prev: 0,
            last_gain_index: 0,
            fs_khz: 0,
            nb_subfr: 0,
            frame_length: 0,
            subfr_length: 0,
            ltp_mem_length: 0,
            lpc_order: 0,
            prev_nlsf_q15: [0; MAX_LPC_ORDER],
            first_frame_after_reset: true,
            n_frames_decoded: 0,
            n_frames_per_packet: 0,
            ec_prev_signal_type: 0,
            ec_prev_lag_index: 0,
            vad_flags: [false; 3],
            lbrr_flag: false,
            lbrr_flags: [false; 3],
            resampler: None,
            indices: Indices::default(),
            prev_signal_type: 0,
            s_ltp: [0; MAX_FRAME_LENGTH],
            s_ltp_q15: [0; 2 * MAX_FRAME_LENGTH],
        }
    }

    pub(crate) fn cb(&self) -> &'static NlsfCb {
        nlsf_cb(self.fs_khz)
    }

    /// silk_decoder_set_fs with an API rate of 48 kHz.
    pub(crate) fn set_fs(&mut self, fs_khz: usize) {
        self.subfr_length = 5 * fs_khz;
        let frame_length = self.nb_subfr * self.subfr_length;
        if self.fs_khz != fs_khz || self.resampler.is_none() {
            self.resampler = Some(Resampler::new(fs_khz as i32 * 1000, 48000));
        }
        if self.fs_khz != fs_khz || frame_length != self.frame_length {
            if self.fs_khz != fs_khz {
                self.ltp_mem_length = 20 * fs_khz;
                self.lpc_order = if fs_khz == 16 { 16 } else { 10 };
                self.first_frame_after_reset = true;
                self.lag_prev = 100;
                self.last_gain_index = 10;
                self.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
                self.out_buf = [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH];
                self.slpc_q14_buf = [0; MAX_LPC_ORDER];
            }
            self.fs_khz = fs_khz;
            self.frame_length = frame_length;
        }
    }

    pub(crate) fn pitch_contour_icdf(&self) -> &'static [u8] {
        pitch_contour_icdf(self.fs_khz, self.nb_subfr)
    }

    pub(crate) fn pitch_low_bits_icdf(&self) -> &'static [u8] {
        pitch_low_bits_icdf(self.fs_khz)
    }

    /// silk_decode_indices
    pub(crate) fn decode_indices(
        &mut self,
        rd: &mut RangeDecoder,
        frame_index: usize,
        decode_lbrr: bool,
        cond_coding: i32,
    ) {
        let cb = self.cb();
        let ix = if decode_lbrr || self.vad_flags[frame_index] {
            rd.icdf(&TYPE_OFFSET_VAD_ICDF, 8) as i32 + 2
        } else {
            rd.icdf(&TYPE_OFFSET_NO_VAD_ICDF, 8) as i32
        };
        self.indices.signal_type = (ix >> 1) as i8;
        self.indices.quant_offset_type = (ix & 1) as i8;

        // Gains
        if cond_coding == CODE_CONDITIONALLY {
            self.indices.gains[0] = rd.icdf(&DELTA_GAIN_ICDF, 8) as i8;
        } else {
            let st = self.indices.signal_type as usize;
            let msb = rd.icdf(&GAIN_ICDF[st * 8..st * 8 + 8], 8) as i32;
            self.indices.gains[0] = (msb << 3) as i8;
            self.indices.gains[0] = self.indices.gains[0].wrapping_add(rd.icdf(&UNIFORM8_ICDF, 8) as i8);
        }
        for i in 1..self.nb_subfr {
            self.indices.gains[i] = rd.icdf(&DELTA_GAIN_ICDF, 8) as i8;
        }

        // NLSF indices
        let st2 = (self.indices.signal_type >> 1) as usize;
        self.indices.nlsf[0] = rd.icdf(&cb.cb1_icdf[st2 * cb.n_vectors..], 8) as i8;
        let mut ec_ix = [0i16; MAX_LPC_ORDER];
        let mut pred = [0u8; MAX_LPC_ORDER];
        nlsf_unpack(&mut ec_ix, &mut pred, cb, self.indices.nlsf[0] as usize);
        for i in 0..cb.order {
            let mut ix = rd.icdf(&cb.ec_icdf[ec_ix[i] as usize..], 8) as i32;
            if ix == 0 {
                ix -= rd.icdf(&NLSF_EXT_ICDF, 8) as i32;
            } else if ix == 2 * NLSF_QUANT_MAX_AMPLITUDE {
                ix += rd.icdf(&NLSF_EXT_ICDF, 8) as i32;
            }
            self.indices.nlsf[i + 1] = (ix - NLSF_QUANT_MAX_AMPLITUDE) as i8;
        }

        self.indices.nlsf_interp_coef_q2 =
            if self.nb_subfr == MAX_NB_SUBFR { rd.icdf(&NLSF_INTERP_FACTOR_ICDF, 8) as i8 } else { 4 };

        if self.indices.signal_type == TYPE_VOICED {
            // Pitch lags
            let mut decode_absolute = true;
            if cond_coding == CODE_CONDITIONALLY && self.ec_prev_signal_type == TYPE_VOICED {
                let mut delta = rd.icdf(&PITCH_DELTA_ICDF, 8) as i32;
                if delta > 0 {
                    delta -= 9;
                    self.indices.lag_index = (self.ec_prev_lag_index as i32 + delta) as i16;
                    decode_absolute = false;
                }
            }
            if decode_absolute {
                let hi = rd.icdf(&PITCH_LAG_ICDF, 8) as i32 * (self.fs_khz as i32 >> 1);
                let lo = rd.icdf(self.pitch_low_bits_icdf(), 8) as i32;
                self.indices.lag_index = (hi as i16).wrapping_add(lo as i16);
            }
            self.ec_prev_lag_index = self.indices.lag_index;
            self.indices.contour_index = rd.icdf(self.pitch_contour_icdf(), 8) as i8;

            // LTP gains
            self.indices.per_index = rd.icdf(&LTP_PER_INDEX_ICDF, 8) as i8;
            let tab: &[u8] = match self.indices.per_index {
                0 => &LTP_GAIN_ICDF_0,
                1 => &LTP_GAIN_ICDF_1,
                _ => &LTP_GAIN_ICDF_2,
            };
            for k in 0..self.nb_subfr {
                self.indices.ltp_index[k] = rd.icdf(tab, 8) as i8;
            }
            self.indices.ltp_scale_index =
                if cond_coding == CODE_INDEPENDENTLY { rd.icdf(&LTPSCALE_ICDF, 8) as i8 } else { 0 };
        }
        self.ec_prev_signal_type = self.indices.signal_type;
        self.indices.seed = rd.icdf(&UNIFORM4_ICDF, 8) as i8;
    }
}

// ---------------------------------------------------------------------
// Excitation (pulses)
// ---------------------------------------------------------------------

fn shell_decode(pulses0: &mut [i16], rd: &mut RangeDecoder, pulses4: i32) {
    fn split(rd: &mut RangeDecoder, p: i32, table: &[u8]) -> (i16, i16) {
        if p > 0 {
            let c1 = rd.icdf(&table[SHELL_CODE_TABLE_OFFSETS[p as usize] as usize..], 8) as i32;
            (c1 as i16, (p - c1) as i16)
        } else {
            (0, 0)
        }
    }
    let mut p3 = [0i16; 2];
    let mut p2 = [0i16; 4];
    let mut p1 = [0i16; 8];
    macro_rules! sp {
        ($dst:expr, $i:expr, $p:expr, $t:expr) => {{
            let (a, b) = split(rd, $p as i32, &$t);
            $dst[$i] = a;
            $dst[$i + 1] = b;
        }};
    }
    sp!(p3, 0, pulses4, SHELL_CODE_TABLE3);
    sp!(p2, 0, p3[0], SHELL_CODE_TABLE2);
    sp!(p1, 0, p2[0], SHELL_CODE_TABLE1);
    sp!(pulses0, 0, p1[0], SHELL_CODE_TABLE0);
    sp!(pulses0, 2, p1[1], SHELL_CODE_TABLE0);
    sp!(p1, 2, p2[1], SHELL_CODE_TABLE1);
    sp!(pulses0, 4, p1[2], SHELL_CODE_TABLE0);
    sp!(pulses0, 6, p1[3], SHELL_CODE_TABLE0);
    sp!(p2, 2, p3[1], SHELL_CODE_TABLE2);
    sp!(p1, 4, p2[2], SHELL_CODE_TABLE1);
    sp!(pulses0, 8, p1[4], SHELL_CODE_TABLE0);
    sp!(pulses0, 10, p1[5], SHELL_CODE_TABLE0);
    sp!(p1, 6, p2[3], SHELL_CODE_TABLE1);
    sp!(pulses0, 12, p1[6], SHELL_CODE_TABLE0);
    sp!(pulses0, 14, p1[7], SHELL_CODE_TABLE0);
}

/// silk_decode_pulses
pub(crate) fn decode_pulses(
    rd: &mut RangeDecoder,
    pulses: &mut [i16],
    signal_type: usize,
    quant_offset_type: usize,
    frame_length: usize,
) {
    let rate_level = rd.icdf(&RATE_LEVELS_ICDF[(signal_type >> 1) * (N_RATE_LEVELS - 1)..], 8);
    let mut iter = frame_length >> 4;
    if iter * SHELL_CODEC_FRAME_LENGTH < frame_length {
        iter += 1;
    }
    let mut sum_pulses = [0i32; MAX_FRAME_LENGTH / SHELL_CODEC_FRAME_LENGTH];
    let mut n_lshifts = [0i32; MAX_FRAME_LENGTH / SHELL_CODEC_FRAME_LENGTH];
    let row = SILK_MAX_PULSES as usize + 2;
    let cdf = &PULSES_PER_BLOCK_ICDF[rate_level * row..];
    for i in 0..iter {
        sum_pulses[i] = rd.icdf(cdf, 8) as i32;
        while sum_pulses[i] == SILK_MAX_PULSES + 1 {
            n_lshifts[i] += 1;
            let off = (N_RATE_LEVELS - 1) * row + (n_lshifts[i] == 10) as usize;
            sum_pulses[i] = rd.icdf(&PULSES_PER_BLOCK_ICDF[off..], 8) as i32;
        }
    }
    for i in 0..iter {
        let blk = &mut pulses[i * 16..i * 16 + 16];
        if sum_pulses[i] > 0 {
            shell_decode(blk, rd, sum_pulses[i]);
        } else {
            blk.fill(0);
        }
    }
    for i in 0..iter {
        if n_lshifts[i] > 0 {
            let nls = n_lshifts[i];
            for q in &mut pulses[i * 16..i * 16 + 16] {
                let mut abs_q = *q as i32;
                for _ in 0..nls {
                    abs_q <<= 1;
                    abs_q += rd.icdf(&LSB_ICDF, 8) as i32;
                }
                *q = abs_q as i16;
            }
            sum_pulses[i] |= nls << 5;
        }
    }
    // Signs
    let icdf_off = 7 * (quant_offset_type + (signal_type << 1));
    let length = (frame_length + SHELL_CODEC_FRAME_LENGTH / 2) >> 4;
    let mut icdf = [0u8, 0u8];
    for i in 0..length {
        let p = sum_pulses[i];
        if p > 0 {
            icdf[0] = SIGN_ICDF[icdf_off + ((p & 0x1F).min(6)) as usize];
            for q in &mut pulses[i * 16..i * 16 + 16] {
                if *q > 0 {
                    let s = rd.icdf(&icdf, 8) as i16;
                    *q *= 2 * s - 1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------
// Parameters and core synthesis
// ---------------------------------------------------------------------

pub(crate) fn lpc_analysis_filter(out: &mut [i16], inp: &[i16], b: &[i16], len: usize, d: usize) {
    #[allow(unused_mut)]
    let mut start = d;
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() && d >= 1 && d <= b.len() && len <= inp.len() && len <= out.len() {
        start = lpc_analysis_filter_neon(out, inp, b, len, d);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() && d >= 2 && d & 1 == 0 && d <= b.len() && len <= inp.len() && len <= out.len() {
        // SAFETY: AVX2 checked, and the bounds the kernel relies on.
        start = unsafe { lpc_analysis_filter_avx2(out, inp, b, len, d) };
    }
    for ix in start..len {
        let mut acc = smulbb(inp[ix - 1] as i32, b[0] as i32);
        for j in 1..d {
            acc = acc.wrapping_add(smulbb(inp[ix - 1 - j] as i32, b[j] as i32));
        }
        let o = ((inp[ix] as i32).wrapping_shl(12)).wrapping_sub(acc);
        out[ix] = sat16(rshift_round(o, 12)) as i16;
    }
    out[..d].fill(0);
}

/// NEON `lpc_analysis_filter` for eight outputs at a time: tap `j` is one widening multiply-
/// accumulate of the eight samples `inp[ix - 1 - j + lane]` by `b[j]`; the 32-bit sums wrap as
/// the scalar ones. Returns the first output index it did not write (`d` plus a multiple of 8).
#[cfg(target_arch = "aarch64")]
fn lpc_analysis_filter_neon(out: &mut [i16], inp: &[i16], b: &[i16], len: usize, d: usize) -> usize {
    use std::arch::aarch64::*;
    let mut ix = d;
    // SAFETY: NEON is baseline. For ix + 8 <= len the loads read inp[ix - d .. ix + 8) (ix >= d,
    // len <= inp.len()) and the store writes out[ix .. ix + 8) (len <= out.len()); b[..d] exists.
    unsafe {
        let ip = inp.as_ptr();
        while ix + 8 <= len {
            let mut lo = vdupq_n_s32(0);
            let mut hi = vdupq_n_s32(0);
            for j in 0..d {
                let x = vld1q_s16(ip.add(ix - 1 - j));
                let bj = *b.get_unchecked(j);
                lo = vmlal_n_s16(lo, vget_low_s16(x), bj);
                hi = vmlal_high_n_s16(hi, x, bj);
            }
            let cur = vld1q_s16(ip.add(ix));
            let o_lo = vsubq_s32(vshll_n_s16::<12>(vget_low_s16(cur)), lo);
            let o_hi = vsubq_s32(vshll_n_s16::<12>(vget_high_s16(cur)), hi);
            // rshift_round(o, 12) = ((o >> 11) + 1) >> 1, then saturate to i16
            let one = vdupq_n_s32(1);
            let r_lo = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<11>(o_lo), one));
            let r_hi = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<11>(o_hi), one));
            vst1q_s16(out.as_mut_ptr().add(ix), vcombine_s16(vqmovn_s32(r_lo), vqmovn_s32(r_hi)));
            ix += 8;
        }
    }
    ix
}

/// AVX2 `lpc_analysis_filter` for eight outputs at a time, two taps per `pmaddwd` (`d` is even).
/// The 32-bit sums wrap as the scalar ones. Returns the first output index it did not write.
///
/// # Safety
/// Needs AVX2, `2 <= d <= b.len()`, `d` even, `len <= inp.len()` and `len <= out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lpc_analysis_filter_avx2(out: &mut [i16], inp: &[i16], b: &[i16], len: usize, d: usize) -> usize {
    use std::arch::x86_64::*;
    let ip = inp.as_ptr();
    let one = _mm256_set1_epi32(1);
    let mut ix = d;
    while ix + 8 <= len {
        let mut acc = _mm256_setzero_si256();
        let mut j = 0;
        while j < d {
            let x0 = _mm_loadu_si128(ip.add(ix - 1 - j) as *const __m128i);
            let x1 = _mm_loadu_si128(ip.add(ix - 2 - j) as *const __m128i);
            let x = _mm256_set_m128i(_mm_unpackhi_epi16(x0, x1), _mm_unpacklo_epi16(x0, x1));
            let pair = (b[j] as u16 as u32 | (b[j + 1] as u16 as u32) << 16) as i32;
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, _mm256_set1_epi32(pair)));
            j += 2;
        }
        let cur = _mm256_cvtepi16_epi32(_mm_loadu_si128(ip.add(ix) as *const __m128i));
        let o = _mm256_sub_epi32(_mm256_slli_epi32::<12>(cur), acc);
        // rshift_round(o, 12) = ((o >> 11) + 1) >> 1, then saturate to i16
        let r = _mm256_srai_epi32::<1>(_mm256_add_epi32(_mm256_srai_epi32::<11>(o), one));
        let packed = _mm_packs_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r));
        _mm_storeu_si128(out.as_mut_ptr().add(ix) as *mut __m128i, packed);
        ix += 8;
    }
    ix
}

/// Short-term (LPC) synthesis of one subframe: sLPC[16 + i] = res[i] + pred,
/// output = sat16(round(sLPC * gain)). `ORDER` is 10 or 16.
#[inline(always)]
fn lpc_synth<const ORDER: usize>(
    s_lpc: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32; MAX_SUB_FRAME_LENGTH],
    a_q12: &[i16; MAX_LPC_ORDER],
    gain_q10: i32,
    out: &mut [i16],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() {
        // SAFETY: AVX2 checked.
        unsafe { lpc_synth_avx2::<ORDER>(s_lpc, res_q14, a_q12, gain_q10, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        lpc_synth_neon::<ORDER>(s_lpc, res_q14, a_q12, gain_q10, out);
        return;
    }
    let mut a = [0i64; ORDER];
    for j in 0..ORDER {
        a[j] = a_q12[j] as i64;
    }
    for i in 0..out.len() {
        // Taps are s[16+i-1-j] * a[j]; each product is truncated by >> 16 like
        // silk_SMLAWB, and the sum wraps in 32 bits (it is exact in 64).
        let w: &[i32; ORDER] = s_lpc[MAX_LPC_ORDER + i - ORDER..MAX_LPC_ORDER + i].try_into().unwrap();
        let mut p = (ORDER >> 1) as i64;
        for j in 0..ORDER {
            p += (w[ORDER - 1 - j] as i64 * a[j]) >> 16;
        }
        let v = res_q14[i].saturating_add(lshift_sat32(p as i32, 4));
        s_lpc[MAX_LPC_ORDER + i] = v;
        out[i] = sat16(rshift_round(smulww(v, gain_q10), 8)) as i16;
    }
}

/// AVX2 `lpc_synth`: taps 2..ORDER-1 (samples at least three iterations
/// old) are summed with 32-bit lanes using the exact split
/// (s*a)>>16 = (s>>16)*a + (((s&0xFFFF)*a)>>16); the two newest taps stay
/// scalar so the vector work is off the recurrence's critical path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lpc_synth_avx2<const ORDER: usize>(
    s_lpc: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32; MAX_SUB_FRAME_LENGTH],
    a_q12: &[i16; MAX_LPC_ORDER],
    gain_q10: i32,
    out: &mut [i16],
) {
    use std::arch::x86_64::*;
    const L: usize = MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER;
    // pb[2 + k] = s_lpc[k]; two zero pads in front.
    let mut pb = [0i32; L + 2];
    pb[2..].copy_from_slice(s_lpc);
    // Lane k of the 16-lane window at iteration i is s_lpc[i - 2 + k], which
    // is tap j = 17 - k.
    let mut c = [0i32; 16];
    for (k, ck) in c.iter_mut().enumerate() {
        let j = 17 - k as i32;
        if j >= 2 && (j as usize) < ORDER {
            *ck = a_q12[j as usize] as i32;
        }
    }
    let c0 = _mm256_loadu_si256(c.as_ptr() as *const __m256i);
    let c1 = _mm256_loadu_si256(c.as_ptr().add(8) as *const __m256i);
    let mask = _mm256_set1_epi32(0xFFFF);
    let a0 = a_q12[0] as i64;
    let a1 = a_q12[1] as i64;
    let p = pb.as_mut_ptr();
    #[inline(always)]
    unsafe fn tap(x: __m256i, c: __m256i, mask: __m256i) -> __m256i {
        let hi = _mm256_mullo_epi32(_mm256_srai_epi32(x, 16), c);
        let lo = _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_and_si256(x, mask), c), 16);
        _mm256_add_epi32(hi, lo)
    }
    for i in 0..out.len() {
        let x0 = _mm256_loadu_si256(p.add(i) as *const __m256i);
        let x1 = _mm256_loadu_si256(p.add(i + 8) as *const __m256i);
        let v = _mm256_add_epi32(tap(x0, c0, mask), tap(x1, c1, mask));
        let v = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
        let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01));
        let older = _mm_cvtsi128_si32(v);
        let s1 = *p.add(2 + MAX_LPC_ORDER + i - 1) as i64;
        let s2 = *p.add(2 + MAX_LPC_ORDER + i - 2) as i64;
        let pred = ((ORDER >> 1) as i32)
            .wrapping_add(older)
            .wrapping_add(((s1 * a0) >> 16) as i32)
            .wrapping_add(((s2 * a1) >> 16) as i32);
        let val = res_q14[i].saturating_add(lshift_sat32(pred, 4));
        *p.add(2 + MAX_LPC_ORDER + i) = val;
        out[i] = sat16(rshift_round(smulww(val, gain_q10), 8)) as i16;
    }
    s_lpc.copy_from_slice(&pb[2..]);
}

/// NEON `lpc_synth`, the same split as `lpc_synth_avx2`: taps 2..ORDER-1 (samples at least
/// three iterations old) are summed 16 at a time off the recurrence's critical path, each as
/// `(s * a) >> 16` of a widening 32x32 -> 64 multiply narrowed by `SHRN`; the two newest taps
/// stay scalar. Integer-exact: the scalar sum of the truncated products wraps in 32 bits.
#[cfg(target_arch = "aarch64")]
fn lpc_synth_neon<const ORDER: usize>(
    s_lpc: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32; MAX_SUB_FRAME_LENGTH],
    a_q12: &[i16; MAX_LPC_ORDER],
    gain_q10: i32,
    out: &mut [i16],
) {
    use std::arch::aarch64::*;
    const L: usize = MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER;
    assert!(out.len() <= MAX_SUB_FRAME_LENGTH);
    // pb[2 + k] = s_lpc[k]; two zero pads in front.
    let mut pb = [0i32; L + 2 + 16];
    pb[2..L + 2].copy_from_slice(s_lpc);
    // Lane k of the 16-lane window at iteration i is s_lpc[i - 2 + k], which is tap j = 17 - k.
    let mut c = [0i32; 16];
    for (k, ck) in c.iter_mut().enumerate() {
        let j = 17 - k as i32;
        if j >= 2 && (j as usize) < ORDER {
            *ck = a_q12[j as usize] as i32;
        }
    }
    let a0 = a_q12[0] as i64;
    let a1 = a_q12[1] as i64;
    let p = pb.as_mut_ptr();
    // SAFETY: NEON is baseline. At iteration i < out.len() <= 80 the window reads pb[i..i + 16]
    // (below L + 2 + 16) and the newest taps pb[2 + 16 + i - 1], pb[2 + 16 + i - 2]; the store
    // is pb[2 + 16 + i] < L + 2.
    unsafe {
        let cv = [
            vld1q_s32(c.as_ptr()),
            vld1q_s32(c.as_ptr().add(4)),
            vld1q_s32(c.as_ptr().add(8)),
            vld1q_s32(c.as_ptr().add(12)),
        ];
        #[inline(always)]
        unsafe fn tap(x: int32x4_t, c: int32x4_t) -> int32x4_t {
            let lo = vshrn_n_s64::<16>(vmull_s32(vget_low_s32(x), vget_low_s32(c)));
            vshrn_high_n_s64::<16>(lo, vmull_high_s32(x, c))
        }
        for i in 0..out.len() {
            let x = p.add(i);
            let v0 = tap(vld1q_s32(x), cv[0]);
            let v1 = tap(vld1q_s32(x.add(4)), cv[1]);
            let v2 = tap(vld1q_s32(x.add(8)), cv[2]);
            let v3 = tap(vld1q_s32(x.add(12)), cv[3]);
            let older = vaddvq_s32(vaddq_s32(vaddq_s32(v0, v1), vaddq_s32(v2, v3)));
            let s1 = *p.add(2 + MAX_LPC_ORDER + i - 1) as i64;
            let s2 = *p.add(2 + MAX_LPC_ORDER + i - 2) as i64;
            let pred = ((ORDER >> 1) as i32)
                .wrapping_add(older)
                .wrapping_add(((s1 * a0) >> 16) as i32)
                .wrapping_add(((s2 * a1) >> 16) as i32);
            let val = res_q14[i].saturating_add(lshift_sat32(pred, 4));
            *p.add(2 + MAX_LPC_ORDER + i) = val;
            out[i] = sat16(rshift_round(smulww(val, gain_q10), 8)) as i16;
        }
    }
    s_lpc.copy_from_slice(&pb[2..L + 2]);
}

impl ChannelState {
    /// silk_decode_parameters
    fn decode_parameters(&mut self, ctrl: &mut Ctrl, cond_coding: i32) {
        let nb = self.nb_subfr;
        // Gains
        let mut prev = self.last_gain_index as i32;
        for k in 0..nb {
            if k == 0 && cond_coding != CODE_CONDITIONALLY {
                prev = (self.indices.gains[0] as i32).max(prev - 16);
            } else {
                let ind_tmp = self.indices.gains[k] as i32 - 4;
                let thr = 2 * 36 - 64 + prev;
                if ind_tmp > thr {
                    prev += (ind_tmp << 1) - thr;
                } else {
                    prev += ind_tmp;
                }
            }
            prev = prev.clamp(0, 63);
            ctrl.gains_q16[k] = log2lin((smulwb(GAIN_INV_SCALE_Q16, prev) + GAIN_OFFSET).min(3967));
        }
        self.last_gain_index = prev as i8;

        // NLSFs
        let cb = self.cb();
        let order = self.lpc_order;
        let mut nlsf = [0i16; MAX_LPC_ORDER];
        nlsf_decode(&mut nlsf, &self.indices.nlsf, cb);
        nlsf2a(&mut ctrl.pred_coef_q12[1], &nlsf, order);
        if self.first_frame_after_reset {
            self.indices.nlsf_interp_coef_q2 = 4;
        }
        if self.indices.nlsf_interp_coef_q2 < 4 {
            let mut nlsf0 = [0i16; MAX_LPC_ORDER];
            let c = self.indices.nlsf_interp_coef_q2 as i32;
            for i in 0..order {
                nlsf0[i] = (self.prev_nlsf_q15[i] as i32 + ((c * (nlsf[i] as i32 - self.prev_nlsf_q15[i] as i32)) >> 2))
                    as i16;
            }
            nlsf2a(&mut ctrl.pred_coef_q12[0], &nlsf0, order);
        } else {
            let (a, b) = ctrl.pred_coef_q12.split_at_mut(1);
            a[0][..order].copy_from_slice(&b[0][..order]);
        }
        self.prev_nlsf_q15[..order].copy_from_slice(&nlsf[..order]);

        if self.indices.signal_type == TYPE_VOICED {
            // silk_decode_pitch
            let (tab, cbk_size): (&[i8], usize) = if self.fs_khz == 8 {
                if nb == 4 {
                    (&CB_LAGS_STAGE2, 11)
                } else {
                    (&CB_LAGS_STAGE2_10MS, 3)
                }
            } else if nb == 4 {
                (&CB_LAGS_STAGE3, 34)
            } else {
                (&CB_LAGS_STAGE3_10MS, 12)
            };
            let min_lag = 2 * self.fs_khz as i32;
            let max_lag = 18 * self.fs_khz as i32;
            let lag = min_lag + self.indices.lag_index as i32;
            for k in 0..nb {
                let l = lag + tab[k * cbk_size + self.indices.contour_index as usize] as i32;
                ctrl.pitch_l[k] = l.clamp(min_lag, max_lag);
            }
            let cbk: &[i8] = match self.indices.per_index {
                0 => &LTP_VQ_Q7_0,
                1 => &LTP_VQ_Q7_1,
                _ => &LTP_VQ_Q7_2,
            };
            for k in 0..nb {
                let ix = self.indices.ltp_index[k] as usize;
                for i in 0..LTP_ORDER {
                    ctrl.ltp_coef_q14[k * LTP_ORDER + i] = ((cbk[ix * LTP_ORDER + i] as i32) << 7) as i16;
                }
            }
            ctrl.ltp_scale_q14 = LTPSCALES_TABLE_Q14[self.indices.ltp_scale_index as usize] as i32;
        } else {
            ctrl.pitch_l = [0; MAX_NB_SUBFR];
            ctrl.ltp_coef_q14 = [0; LTP_ORDER * MAX_NB_SUBFR];
            self.indices.per_index = 0;
            ctrl.ltp_scale_q14 = 0;
        }
    }

    /// silk_decode_core: excitation + LTP + LPC synthesis for one frame.
    fn decode_core(&mut self, ctrl: &mut Ctrl, xq: &mut [i16], pulses: &[i16]) {
        let subfr = self.subfr_length;
        let order = self.lpc_order;
        let ltp_mem = self.ltp_mem_length;
        let signal_type = self.indices.signal_type;
        let offset_q10 = QUANTIZATION_OFFSETS_Q10
            [((signal_type >> 1) as usize) * 2 + self.indices.quant_offset_type as usize]
            as i32;
        let interp_flag = self.indices.nlsf_interp_coef_q2 < 4;

        // Excitation
        let mut rand_seed = self.indices.seed as i32;
        for i in 0..self.frame_length {
            rand_seed = 907633515i32.wrapping_add(rand_seed.wrapping_mul(196314165));
            let mut e = (pulses[i] as i32) << 14;
            if e > 0 {
                e -= QUANT_LEVEL_ADJUST_Q10 << 4;
            } else if e < 0 {
                e += QUANT_LEVEL_ADJUST_Q10 << 4;
            }
            e += offset_q10 << 4;
            if rand_seed < 0 {
                e = -e;
            }
            self.exc_q14[i] = e;
            rand_seed = rand_seed.wrapping_add(pulses[i] as i32);
        }

        let mut s_lpc = [0i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER];
        s_lpc[..MAX_LPC_ORDER].copy_from_slice(&self.slpc_q14_buf);
        let mut res_q14 = [0i32; MAX_SUB_FRAME_LENGTH];
        let mut s_ltp_buf_idx = ltp_mem;
        let mut lag;

        for k in 0..self.nb_subfr {
            let a_q12: [i16; MAX_LPC_ORDER] = ctrl.pred_coef_q12[k >> 1];
            let b_q14 = &ctrl.ltp_coef_q14[k * LTP_ORDER..k * LTP_ORDER + LTP_ORDER];
            let gain_q10 = ctrl.gains_q16[k] >> 6;
            let mut inv_gain_q31 = inverse32_varq(ctrl.gains_q16[k], 47);

            let gain_adj_q16 = if ctrl.gains_q16[k] != self.prev_gain_q16 {
                let g = div32_varq(self.prev_gain_q16, ctrl.gains_q16[k], 16);
                for v in s_lpc.iter_mut().take(MAX_LPC_ORDER) {
                    *v = smulww(g, *v);
                }
                g
            } else {
                1 << 16
            };
            self.prev_gain_q16 = ctrl.gains_q16[k];

            let voiced = signal_type == TYPE_VOICED;
            if voiced {
                lag = ctrl.pitch_l[k] as usize;
                if k == 0 || (k == 2 && interp_flag) {
                    let start_idx = ltp_mem - lag - order - LTP_ORDER / 2;
                    if k == 2 {
                        self.out_buf[ltp_mem..ltp_mem + 2 * subfr].copy_from_slice(&xq[..2 * subfr]);
                    }
                    lpc_analysis_filter(
                        &mut self.s_ltp[start_idx..],
                        &self.out_buf[start_idx + k * subfr..],
                        &a_q12,
                        ltp_mem - start_idx,
                        order,
                    );
                    if k == 0 {
                        inv_gain_q31 = smulwb(inv_gain_q31, ctrl.ltp_scale_q14).wrapping_shl(2);
                    }
                    for i in 0..lag + LTP_ORDER / 2 {
                        self.s_ltp_q15[s_ltp_buf_idx - i - 1] =
                            smulwb(inv_gain_q31, self.s_ltp[ltp_mem - i - 1] as i32);
                    }
                } else if gain_adj_q16 != 1 << 16 {
                    for i in 0..lag + LTP_ORDER / 2 {
                        let p = &mut self.s_ltp_q15[s_ltp_buf_idx - i - 1];
                        *p = smulww(gain_adj_q16, *p);
                    }
                }

                // Long-term prediction
                let mut base = s_ltp_buf_idx - lag + LTP_ORDER / 2;
                for i in 0..subfr {
                    let q = &self.s_ltp_q15;
                    let mut p = 2i32;
                    p = smlawb(p, q[base], b_q14[0] as i32);
                    p = smlawb(p, q[base - 1], b_q14[1] as i32);
                    p = smlawb(p, q[base - 2], b_q14[2] as i32);
                    p = smlawb(p, q[base - 3], b_q14[3] as i32);
                    p = smlawb(p, q[base - 4], b_q14[4] as i32);
                    base += 1;
                    res_q14[i] = self.exc_q14[k * subfr + i].wrapping_add(p.wrapping_shl(1));
                    self.s_ltp_q15[s_ltp_buf_idx] = res_q14[i].wrapping_shl(1);
                    s_ltp_buf_idx += 1;
                }
            } else {
                res_q14[..subfr].copy_from_slice(&self.exc_q14[k * subfr..(k + 1) * subfr]);
            }

            // Short-term prediction
            let out = &mut xq[k * subfr..(k + 1) * subfr];
            if order == 16 {
                lpc_synth::<16>(&mut s_lpc, &res_q14, &a_q12, gain_q10, out);
            } else {
                lpc_synth::<10>(&mut s_lpc, &res_q14, &a_q12, gain_q10, out);
            }
            s_lpc.copy_within(subfr..subfr + MAX_LPC_ORDER, 0);
        }
        self.slpc_q14_buf.copy_from_slice(&s_lpc[..MAX_LPC_ORDER]);
    }

    /// silk_decode_frame for a received (non-lost) frame.
    fn decode_frame(&mut self, rd: &mut RangeDecoder, out: &mut [i16], cond_coding: i32) {
        let l = self.frame_length;
        let mut pulses = [0i16; MAX_FRAME_LENGTH + SHELL_CODEC_FRAME_LENGTH];
        let mut ctrl = Ctrl {
            pitch_l: [0; MAX_NB_SUBFR],
            gains_q16: [0; MAX_NB_SUBFR],
            pred_coef_q12: [[0; MAX_LPC_ORDER]; 2],
            ltp_coef_q14: [0; LTP_ORDER * MAX_NB_SUBFR],
            ltp_scale_q14: 0,
        };
        self.decode_indices(rd, self.n_frames_decoded, false, cond_coding);
        decode_pulses(rd, &mut pulses, self.indices.signal_type as usize, self.indices.quant_offset_type as usize, l);
        self.decode_parameters(&mut ctrl, cond_coding);
        self.decode_core(&mut ctrl, out, &pulses);

        let mv = self.ltp_mem_length - l;
        self.out_buf.copy_within(l..l + mv, 0);
        self.out_buf[mv..mv + l].copy_from_slice(&out[..l]);

        self.prev_signal_type = self.indices.signal_type;
        self.first_frame_after_reset = false;
        self.lag_prev = ctrl.pitch_l[self.nb_subfr - 1];
    }
}

/// silk_stereo_decode_pred: two mid->side predictors in Q13.
fn stereo_decode_pred(rd: &mut RangeDecoder, pred_q13: &mut [i32; 2]) {
    let n = rd.icdf(&STEREO_PRED_JOINT_ICDF, 8) as i32;
    let mut ix = [[0i32; 3]; 2];
    ix[0][2] = n / 5;
    ix[1][2] = n - 5 * ix[0][2];
    for row in ix.iter_mut() {
        row[0] = rd.icdf(&UNIFORM3_ICDF, 8) as i32;
        row[1] = rd.icdf(&UNIFORM5_ICDF, 8) as i32;
    }
    for n in 0..2 {
        ix[n][0] += 3 * ix[n][2];
        let low = STEREO_PRED_QUANT_Q13[ix[n][0] as usize] as i32;
        let step = smulwb(STEREO_PRED_QUANT_Q13[ix[n][0] as usize + 1] as i32 - low, 6554);
        pred_q13[n] = low + smulbb(step, 2 * ix[n][1] + 1);
    }
    pred_q13[0] -= pred_q13[1];
}

/// silk_stereo_dec_state plus channel bookkeeping of `silk_decoder`.
pub struct SilkDecoder {
    ch: [ChannelState; 2],
    n_channels_api: usize,
    n_channels_internal: usize,
    pred_prev_q13: [i32; 2],
    s_mid: [i16; 2],
    s_side: [i16; 2],
    prev_decode_only_middle: bool,
    scratch: Option<Box<Scratch>>,
}

/// Per-call work buffers, kept to avoid re-zeroing them for every frame.
struct Scratch {
    tmp: [[i16; MAX_FRAME_LENGTH + 2]; 2],
    pcm: [[i16; 960]; 2],
}

impl Default for Box<Scratch> {
    fn default() -> Self {
        Box::new(Scratch { tmp: [[0; MAX_FRAME_LENGTH + 2]; 2], pcm: [[0; 960]; 2] })
    }
}

impl Default for SilkDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SilkDecoder {
    pub fn new() -> Self {
        SilkDecoder {
            ch: [ChannelState::new(), ChannelState::new()],
            n_channels_api: 0,
            n_channels_internal: 0,
            pred_prev_q13: [0; 2],
            s_mid: [0; 2],
            s_side: [0; 2],
            prev_decode_only_middle: false,
            scratch: None,
        }
    }

    /// silk_ResetDecoder: channel and stereo state; channel counts are kept.
    pub fn reset(&mut self) {
        self.ch = [ChannelState::new(), ChannelState::new()];
        self.pred_prev_q13 = [0; 2];
        self.s_mid = [0; 2];
        self.s_side = [0; 2];
        self.prev_decode_only_middle = false;
    }

    /// Decodes all SILK frames of one Opus frame (`channels` = stream
    /// channels) from a shared range decoder, appending interleaved stereo
    /// 48 kHz samples to `out`.
    pub fn decode_with(
        &mut self,
        rd: &mut RangeDecoder,
        fs_khz: usize,
        payload_ms: usize,
        channels: usize,
        out: &mut [f32],
    ) -> Result<(), SilkError> {
        let total = payload_ms * 48;
        let mut decoded = 0usize;
        while decoded < total {
            decoded += self.decode_call(rd, fs_khz, payload_ms, channels, decoded == 0, &mut out[2 * decoded..])?;
        }
        Ok(())
    }

    /// One call of silk_Decode (normal decoding, stereo API): one 10 or 20 ms
    /// frame per channel. Returns the number of 48 kHz samples produced.
    fn decode_call(
        &mut self,
        rd: &mut RangeDecoder,
        fs_khz: usize,
        payload_ms: usize,
        nch: usize,
        new_packet: bool,
        out: &mut [f32],
    ) -> Result<usize, SilkError> {
        if new_packet {
            for n in 0..nch {
                self.ch[n].n_frames_decoded = 0;
            }
        }
        if nch > self.n_channels_internal {
            self.ch[1] = ChannelState::new();
        }
        let stereo_to_mono = nch == 1 && self.n_channels_internal == 2 && fs_khz == self.ch[0].fs_khz;
        if self.ch[0].n_frames_decoded == 0 {
            let (nfpp, nb_subfr) = match payload_ms {
                10 => (1, 2),
                20 => (1, 4),
                40 => (2, 4),
                60 => (3, 4),
                _ => return Err(SilkError::Corrupt),
            };
            for n in 0..nch {
                self.ch[n].n_frames_per_packet = nfpp;
                self.ch[n].nb_subfr = nb_subfr;
                self.ch[n].set_fs(fs_khz);
            }
        }
        if nch == 2 && (self.n_channels_api == 1 || self.n_channels_internal == 1) {
            self.pred_prev_q13 = [0; 2];
            self.s_side = [0; 2];
            self.ch[1].resampler = self.ch[0].resampler.clone();
        }
        self.n_channels_api = 2;
        self.n_channels_internal = nch;

        let mut ms_pred = [0i32; 2];
        let mut decode_only_middle = false;
        if self.ch[0].n_frames_decoded == 0 {
            for n in 0..nch {
                let c = &mut self.ch[n];
                for i in 0..c.n_frames_per_packet {
                    c.vad_flags[i] = rd.bit_logp(1);
                }
                c.lbrr_flag = rd.bit_logp(1);
            }
            for n in 0..nch {
                let c = &mut self.ch[n];
                c.lbrr_flags = [false; 3];
                if c.lbrr_flag {
                    let nfpp = c.n_frames_per_packet;
                    if nfpp == 1 {
                        c.lbrr_flags[0] = true;
                    } else {
                        let tab: &[u8] = if nfpp == 2 { &LBRR_FLAGS_2_ICDF } else { &LBRR_FLAGS_3_ICDF };
                        let sym = rd.icdf(tab, 8) as u32 + 1;
                        for i in 0..nfpp {
                            c.lbrr_flags[i] = (sym >> i) & 1 != 0;
                        }
                    }
                }
            }
            // Regular decoding: parse and discard all LBRR data.
            for i in 0..self.ch[0].n_frames_per_packet {
                for n in 0..nch {
                    if !self.ch[n].lbrr_flags[i] {
                        continue;
                    }
                    if nch == 2 && n == 0 {
                        stereo_decode_pred(rd, &mut ms_pred);
                        if !self.ch[1].lbrr_flags[i] {
                            decode_only_middle = rd.icdf(&STEREO_ONLY_CODE_MID_ICDF, 8) != 0;
                        }
                    }
                    let c = &mut self.ch[n];
                    let cond = if i > 0 && c.lbrr_flags[i - 1] { CODE_CONDITIONALLY } else { CODE_INDEPENDENTLY };
                    let mut pulses = [0i16; MAX_FRAME_LENGTH + SHELL_CODEC_FRAME_LENGTH];
                    c.decode_indices(rd, i, true, cond);
                    decode_pulses(
                        rd,
                        &mut pulses,
                        c.indices.signal_type as usize,
                        c.indices.quant_offset_type as usize,
                        c.frame_length,
                    );
                }
            }
        }

        if nch == 2 {
            stereo_decode_pred(rd, &mut ms_pred);
            let fi = self.ch[0].n_frames_decoded;
            decode_only_middle =
                if !self.ch[1].vad_flags[fi] { rd.icdf(&STEREO_ONLY_CODE_MID_ICDF, 8) != 0 } else { false };
        }
        if nch == 2 && !decode_only_middle && self.prev_decode_only_middle {
            let c = &mut self.ch[1];
            c.out_buf = [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH];
            c.slpc_q14_buf = [0; MAX_LPC_ORDER];
            c.lag_prev = 100;
            c.last_gain_index = 10;
            c.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
            c.first_frame_after_reset = true;
        }

        let n = self.ch[0].frame_length;
        let mut sc = self.scratch.take().unwrap_or_default();
        let tmp = &mut sc.tmp;
        for c in 0..nch {
            if c == 0 || !decode_only_middle {
                let fi = self.ch[0].n_frames_decoded as i32 - c as i32;
                let cond = if fi <= 0 {
                    CODE_INDEPENDENTLY
                } else if c > 0 && self.prev_decode_only_middle {
                    CODE_INDEPENDENTLY_NO_LTP_SCALING
                } else {
                    CODE_CONDITIONALLY
                };
                self.ch[c].decode_frame(rd, &mut tmp[c][2..2 + n], cond);
            } else {
                tmp[c][2..2 + n].fill(0);
            }
            self.ch[c].n_frames_decoded += 1;
        }

        let fs = self.ch[0].fs_khz;
        if nch == 2 {
            let [t0, t1] = tmp;
            self.ms_to_lr(t0, t1, &ms_pred, fs, n);
        } else {
            tmp[0][0] = self.s_mid[0];
            tmp[0][1] = self.s_mid[1];
            self.s_mid = [tmp[0][n], tmp[0][n + 1]];
        }

        let n_out = n * 48 / fs;
        let pcm = &mut sc.pcm;
        if nch == 2
            && self.ch[0].resampler.as_ref().map(|r| (r.fs_in_khz, r.fs_out_khz))
                == self.ch[1].resampler.as_ref().map(|r| (r.fs_in_khz, r.fs_out_khz))
        {
            let (c0, c1) = self.ch.split_at_mut(1);
            let (p0, p1) = pcm.split_at_mut(1);
            Resampler::process_pair(
                c0[0].resampler.as_mut().unwrap(),
                c1[0].resampler.as_mut().unwrap(),
                &mut p0[0][..n_out],
                &mut p1[0][..n_out],
                &tmp[0][1..1 + n],
                &tmp[1][1..1 + n],
            );
        } else {
            for c in 0..nch {
                let rs = self.ch[c].resampler.as_mut().unwrap();
                rs.process(&mut pcm[c][..n_out], &tmp[c][1..1 + n]);
            }
        }
        if nch == 1 {
            if stereo_to_mono {
                let rs = self.ch[1].resampler.as_mut().unwrap();
                rs.process(&mut pcm[1][..n_out], &tmp[0][1..1 + n]);
            } else {
                pcm[1] = pcm[0];
            }
        }
        const S: f32 = 1.0 / 32768.0;
        let (l, r) = (&pcm[0][..n_out], &pcm[1][..n_out]);
        for (i, o) in out[..2 * n_out].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            o[0] = l[i] as f32 * S;
            o[1] = r[i] as f32 * S;
        }
        self.scratch = Some(sc);
        self.prev_decode_only_middle = decode_only_middle;
        Ok(n_out)
    }

    /// silk_stereo_MS_to_LR on the two delay-buffered channel signals.
    fn ms_to_lr(&mut self, x1: &mut [i16], x2: &mut [i16], pred_q13: &[i32; 2], fs_khz: usize, n: usize) {
        x1[..2].copy_from_slice(&self.s_mid);
        x2[..2].copy_from_slice(&self.s_side);
        self.s_mid = [x1[n], x1[n + 1]];
        self.s_side = [x2[n], x2[n + 1]];
        let mut pred0 = self.pred_prev_q13[0];
        let mut pred1 = self.pred_prev_q13[1];
        let interp = 8 * fs_khz;
        let denom_q16 = (1i32 << 16) / interp as i32;
        let delta0 = rshift_round(smulbb(pred_q13[0] - pred0, denom_q16), 16);
        let delta1 = rshift_round(smulbb(pred_q13[1] - pred1, denom_q16), 16);
        for i in 0..n {
            if i < interp {
                pred0 += delta0;
                pred1 += delta1;
            } else if i == interp {
                pred0 = pred_q13[0];
                pred1 = pred_q13[1];
            }
            let mut sum = ((x1[i] as i32 + x1[i + 2] as i32) + ((x1[i + 1] as i32) << 1)) << 9;
            sum = smlawb((x2[i + 1] as i32) << 8, sum, pred0);
            sum = smlawb(sum, (x1[i + 1] as i32) << 11, pred1);
            x2[i + 1] = sat16(rshift_round(sum, 8)) as i16;
        }
        self.pred_prev_q13 = *pred_q13;
        for i in 0..n {
            let a = x1[i + 1] as i32;
            let b = x2[i + 1] as i32;
            x1[i + 1] = sat16(a + b) as i16;
            x2[i + 1] = sat16(a - b) as i16;
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod fir_neon_tests {
    use super::*;

    /// `fir_batch_neon` equals the scalar polyphase loop for every resampler rate pair.
    #[test]
    fn fir_batch_matches_scalar() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (seed >> 33) as i32;
            match seed & 3 {
                0 => v as i16,
                1 => (v >> 4) as i16,
                2 => [i16::MIN, i16::MAX, -1, 0][(v & 3) as usize],
                _ => (v >> 9) as i16,
            }
        };
        for fs in [8000, 12000, 16000] {
            let r = Resampler::new(fs, 48000);
            for n_in in [1usize, 5, 40, 80, 160] {
                let buf: Vec<i16> = (0..2 * n_in + RESAMPLER_ORDER_FIR_12).map(|_| rnd()).collect();
                let max_index_q16 = (n_in as i32) << 17;
                let mut want = vec![0i16; 8 * n_in + 16];
                let mut index = 0i32;
                let mut w = 0;
                while index < max_index_q16 {
                    let t = smulwb(index & 0xFFFF, 12) as usize;
                    let b: &[i16; 8] = buf[(index >> 16) as usize..][..8].try_into().unwrap();
                    let mut acc = 0i32;
                    for k in 0..8 {
                        acc = acc.wrapping_add(smulbb(b[k] as i32, r.coefs[t][k] as i32));
                    }
                    want[w] = sat16(rshift_round(acc, 15)) as i16;
                    w += 1;
                    index = index.wrapping_add(r.inv_ratio_q16);
                }
                let mut got = vec![0i16; 8 * n_in + 16];
                let n = Resampler::fir(&r.coefs, r.inv_ratio_q16, &buf, n_in, &mut got);
                assert_eq!(n, w, "fs {fs} n_in {n_in}");
                assert_eq!(got[..n], want[..n], "fs {fs} n_in {n_in}");
            }
        }
    }

    /// `lpc_synth_neon` equals the scalar `i64` recurrence, for both LPC orders.
    #[test]
    fn lpc_synth_matches_scalar() {
        let mut seed = 0xD1B54A32D192ED03u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as i32
        };
        for trial in 0..400 {
            let n = [40usize, 60, 80][trial % 3];
            let shift = [0, 6, 12, 18][(trial / 3) % 4];
            let mut s_lpc = [0i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER];
            for v in s_lpc.iter_mut().take(MAX_LPC_ORDER) {
                *v = rnd() >> (shift / 2 + 2);
            }
            let res: [i32; MAX_SUB_FRAME_LENGTH] = std::array::from_fn(|_| rnd() >> (shift + 4));
            let a: [i16; MAX_LPC_ORDER] = std::array::from_fn(|_| (rnd() >> (16 + (trial & 3) * 2)) as i16);
            let gain = (rnd() >> 12).abs() | 1;
            for order in [10usize, 16] {
                let (mut s_ref, mut out_ref) = (s_lpc, vec![0i16; n]);
                let mut aa = [0i64; MAX_LPC_ORDER];
                for j in 0..order {
                    aa[j] = a[j] as i64;
                }
                for i in 0..n {
                    let mut p = (order >> 1) as i64;
                    for j in 0..order {
                        p += (s_ref[MAX_LPC_ORDER + i - 1 - j] as i64 * aa[j]) >> 16;
                    }
                    let v = res[i].saturating_add(lshift_sat32(p as i32, 4));
                    s_ref[MAX_LPC_ORDER + i] = v;
                    out_ref[i] = sat16(rshift_round(smulww(v, gain), 8)) as i16;
                }
                let (mut s_got, mut out_got) = (s_lpc, vec![0i16; n]);
                if order == 16 {
                    lpc_synth_neon::<16>(&mut s_got, &res, &a, gain, &mut out_got);
                } else {
                    lpc_synth_neon::<10>(&mut s_got, &res, &a, gain, &mut out_got);
                }
                assert_eq!(out_got, out_ref, "trial {trial} order {order}");
                assert_eq!(
                    s_got[..MAX_LPC_ORDER + n],
                    s_ref[..MAX_LPC_ORDER + n],
                    "state, trial {trial} order {order}"
                );
            }
        }
    }

    /// `lpc_analysis_filter` (NEON and AVX2 paths) equals the scalar loop.
    #[test]
    fn lpc_analysis_filter_matches_scalar() {
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (seed >> 33) as i32;
            match seed & 3 {
                0 => v as i16,
                1 => (v >> 6) as i16,
                2 => [i16::MIN, i16::MAX][(v & 1) as usize],
                _ => (v >> 10) as i16,
            }
        };
        for trial in 0..300 {
            let len = [17usize, 20, 40, 64, 80, 160, 321][trial % 7];
            let d = [6usize, 10, 12, 16][trial % 4];
            let inp: Vec<i16> = (0..len).map(|_| rnd()).collect();
            let b: Vec<i16> = (0..16).map(|_| rnd()).collect();
            let mut got = vec![7i16; len];
            lpc_analysis_filter(&mut got, &inp, &b, len, d);
            let mut want = vec![0i16; len];
            for ix in d..len {
                let mut acc = 0i32;
                for j in 0..d {
                    acc = acc.wrapping_add(smulbb(inp[ix - 1 - j] as i32, b[j] as i32));
                }
                want[ix] = sat16(rshift_round(((inp[ix] as i32).wrapping_shl(12)).wrapping_sub(acc), 12)) as i16;
            }
            assert_eq!(got, want, "trial {trial} len {len} d {d}");
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod up2_tests {
    use super::*;

    fn rng(s: &mut u64) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 16) as u32
    }

    /// `up2_block_avx2` against `up2_step`, mono and stereo, from random and extreme states, on
    /// random, full-scale and silent input, over several blocks (the state carries over).
    #[test]
    fn up2_block_matches_scalar() {
        if !crate::arch::cpu::avx2() {
            return;
        }
        let mut s = 0x5851_f42d_4c95_7f2du64;
        for case in 0..300 {
            let n = 1 + (rng(&mut s) % 330) as usize;
            let mut st_a = [0i32; 6];
            let mut st_b = [0i32; 6];
            for v in st_a.iter_mut().chain(st_b.iter_mut()) {
                *v = match case % 3 {
                    0 => 0,
                    1 => (rng(&mut s) as i32) >> 8,
                    _ => rng(&mut s) as i32, // anything, wrapping included
                };
            }
            let gen = |s: &mut u64| -> Vec<i16> {
                (0..n)
                    .map(|_| match case % 4 {
                        0 => 0,
                        1 => {
                            if rng(s) & 1 == 0 {
                                i16::MAX
                            } else {
                                i16::MIN
                            }
                        }
                        _ => rng(s) as i16,
                    })
                    .collect()
            };
            let (xa, xb) = (gen(&mut s), gen(&mut s));
            // Scalar reference, two blocks in a row.
            let (mut ra, mut rb) = (st_a, st_b);
            let (mut wa, mut wb) = (vec![0i16; 2 * n], vec![0i16; 2 * n]);
            for k in 0..n {
                let (e, o) = Resampler::up2_step(&mut ra, xa[k]);
                wa[2 * k] = e;
                wa[2 * k + 1] = o;
                let (e, o) = Resampler::up2_step(&mut rb, xb[k]);
                wb[2 * k] = e;
                wb[2 * k + 1] = o;
            }
            // Stereo.
            let (mut va, mut vb) = (st_a, st_b);
            let (mut ga, mut gb) = (vec![0i16; 2 * n], vec![0i16; 2 * n]);
            // SAFETY: AVX2 checked above.
            unsafe { up2_block_avx2(&mut va, Some(&mut vb), &xa, &xb, &mut ga, &mut gb) };
            assert_eq!((&ga, &gb, va, vb), (&wa, &wb, ra, rb), "stereo case {case} n {n}");
            // Mono (channel a only).
            let mut ma = st_a;
            let mut ha = vec![0i16; 2 * n];
            // SAFETY: as above.
            unsafe { up2_block_avx2(&mut ma, None, &xa, &[], &mut ha, &mut []) };
            assert_eq!((&ha, ma), (&wa, ra), "mono case {case} n {n}");
        }
    }
}
