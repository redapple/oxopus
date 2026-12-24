//! Normalised line spectral frequencies: index unpacking, stabilisation, decoding and the
//! conversion to LPC coefficients (`silk/NLSF_*.c`, `silk/bwexpander*.c`, `silk/LPC_*.c`).

use crate::silk::tables::*;

use crate::silk::codebooks::{NlsfCb};
use crate::silk::define::{A_LIMIT_Q24, CHIRP_0_999_Q16, MAX_LPC_ORDER, MAX_LPC_STABILIZE_ITERATIONS, MIN_INV_GAIN_Q30, NLSF_LEVEL_ADJ_Q10, NLSF_QUANT_MAX_AMPLITUDE};
use crate::silk::fixed::{clz32, inverse32_varq, rshift_round, rshift_round64, sat16, smlawb, smmul, smulbb, smulww};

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

/// `silk_bwexpander` (int16 coefficients).
pub(crate) fn bwexpander(ar: &mut [i16], d: usize, mut chirp_q16: i32) {
    let chirp_minus_one = chirp_q16.wrapping_sub(65536);
    for a in ar.iter_mut().take(d - 1) {
        *a = rshift_round(chirp_q16.wrapping_mul(*a as i32), 16) as i16;
        chirp_q16 = chirp_q16.wrapping_add(rshift_round(chirp_q16.wrapping_mul(chirp_minus_one), 16));
    }
    ar[d - 1] = rshift_round(chirp_q16.wrapping_mul(ar[d - 1] as i32), 16) as i16;
}

pub(crate) fn lpc_fit(a_qout: &mut [i16], a_qin: &mut [i32], qout: u32, qin: u32, d: usize) {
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
