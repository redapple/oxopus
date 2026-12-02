//! SILK decoder (mono, SILK-only), a literal port of libopus' fixed-point
//! SILK decode path. Everything here is integer arithmetic, so the output
//! is bit-exact with libopus by construction (unlike the float CELT path,
//! no care about operation order is needed beyond mirroring the C macros).
//!
//! Not implemented: stereo, hybrid, packet loss concealment, comfort noise,
//! LBRR (in-band FEC) *decoding* (LBRR data is parsed and skipped, as libopus
//! does for normally received packets).

use crate::range::RangeDecoder;
use crate::silk_tables::*;

const MAX_LPC_ORDER: usize = 16;
const MAX_NB_SUBFR: usize = 4;
const LTP_ORDER: usize = 5;
const MAX_FRAME_LENGTH: usize = 320;
const MAX_SUB_FRAME_LENGTH: usize = 80;
const SHELL_CODEC_FRAME_LENGTH: usize = 16;
const SILK_MAX_PULSES: i32 = 16;
const N_RATE_LEVELS: usize = 10;
const NLSF_QUANT_MAX_AMPLITUDE: i32 = 4;
const MAX_LPC_STABILIZE_ITERATIONS: i32 = 16;
const QUANT_LEVEL_ADJUST_Q10: i32 = 80;

const TYPE_NO_VOICE_ACTIVITY: i8 = 0;
const TYPE_VOICED: i8 = 2;

const CODE_INDEPENDENTLY: i32 = 0;
const CODE_CONDITIONALLY: i32 = 2;

// SILK_FIX_CONST values computed by libopus' macros (see tools/).
const A_LIMIT_Q24: i32 = 16773022; // 0.99975 in Q24
const MIN_INV_GAIN_Q30: i32 = 107374; // 1 / MAX_PREDICTION_POWER_GAIN in Q30
const CHIRP_0_999_Q16: i32 = 65470;
const NLSF_LEVEL_ADJ_Q10: i32 = 102;
const GAIN_OFFSET: i32 = 2090;
const GAIN_INV_SCALE_Q16: i32 = 1907825;

// ---------------------------------------------------------------------
// Fixed-point macros (silk/macros.h, SigProc_FIX.h; 64-bit variants)
// ---------------------------------------------------------------------

#[inline(always)]
fn smulwb(a: i32, b: i32) -> i32 {
    ((a as i64 * (b as i16) as i64) >> 16) as i32
}
#[inline(always)]
fn smlawb(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add(((b as i64 * (c as i16) as i64) >> 16) as i32)
}
#[inline(always)]
fn smulww(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 16) as i32
}
#[inline(always)]
fn smlaww(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add(((b as i64 * c as i64) >> 16) as i32)
}
#[inline(always)]
fn smulbb(a: i32, b: i32) -> i32 {
    (a as i16 as i32) * (b as i16 as i32)
}
#[inline(always)]
fn smmul(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 32) as i32
}
#[inline(always)]
fn rshift_round(a: i32, s: u32) -> i32 {
    if s == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (s - 1)).wrapping_add(1)) >> 1
    }
}
#[inline(always)]
fn rshift_round64(a: i64, s: u32) -> i64 {
    if s == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (s - 1)) + 1) >> 1
    }
}
#[inline(always)]
fn sat16(a: i32) -> i32 {
    a.clamp(-32768, 32767)
}
#[inline(always)]
fn lshift_sat32(a: i32, s: u32) -> i32 {
    a.clamp(i32::MIN >> s, i32::MAX >> s).wrapping_shl(s)
}
#[inline(always)]
fn clz32(x: i32) -> i32 {
    x.leading_zeros() as i32
}
#[inline(always)]
#[allow(dead_code)]
fn ror32(a: i32, rot: i32) -> i32 {
    let x = a as u32;
    if rot >= 0 {
        x.rotate_right(rot as u32) as i32
    } else {
        x.rotate_left((-rot) as u32) as i32
    }
}

/// silk_log2lin: approximation of 2^(x/128).
fn log2lin(in_log_q7: i32) -> i32 {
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
fn div32_varq(a32: i32, b32: i32, qres: i32) -> i32 {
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
fn inverse32_varq(b32: i32, qres: i32) -> i32 {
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

struct NlsfCb {
    n_vectors: usize,
    order: usize,
    quant_step_size_q16: i32,
    cb1_nlsf_q8: &'static [u8],
    cb1_wght_q9: &'static [i16],
    cb1_icdf: &'static [u8],
    pred_q8: &'static [u8],
    ec_sel: &'static [u8],
    ec_icdf: &'static [u8],
    delta_min_q15: &'static [i16],
}

static CB_NB_MB: NlsfCb = NlsfCb {
    n_vectors: 32,
    order: 10,
    quant_step_size_q16: 11796,
    cb1_nlsf_q8: &NLSF_NB_MB_CB1_NLSF_Q8,
    cb1_wght_q9: &NLSF_NB_MB_CB1_WGHT_Q9,
    cb1_icdf: &NLSF_NB_MB_CB1_ICDF,
    pred_q8: &NLSF_NB_MB_PRED_Q8,
    ec_sel: &NLSF_NB_MB_EC_SEL,
    ec_icdf: &NLSF_NB_MB_EC_ICDF,
    delta_min_q15: &NLSF_NB_MB_DELTA_MIN_Q15,
};

static CB_WB: NlsfCb = NlsfCb {
    n_vectors: 32,
    order: 16,
    quant_step_size_q16: 9830,
    cb1_nlsf_q8: &NLSF_WB_CB1_NLSF_Q8,
    cb1_wght_q9: &NLSF_WB_CB1_WGHT_Q9,
    cb1_icdf: &NLSF_WB_CB1_ICDF,
    pred_q8: &NLSF_WB_PRED_Q8,
    ec_sel: &NLSF_WB_EC_SEL,
    ec_icdf: &NLSF_WB_EC_ICDF,
    delta_min_q15: &NLSF_WB_DELTA_MIN_Q15,
};

/// silk_NLSF_unpack: entropy-table offsets and predictors for a first-stage index.
fn nlsf_unpack(ec_ix: &mut [i16; MAX_LPC_ORDER], pred_q8: &mut [u8; MAX_LPC_ORDER], cb: &NlsfCb, cb1: usize) {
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

fn nlsf_stabilize(nlsf: &mut [i16], ndelta_min: &[i16], l: usize) {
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
            nlsf[idx - 1] = center.wrapping_sub((ndelta_min[idx] >> 1) as i16);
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
fn nlsf_decode(nlsf_q15: &mut [i16; MAX_LPC_ORDER], indices: &[i8], cb: &NlsfCb) {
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

fn bwexpander_32(ar: &mut [i32], d: usize, mut chirp_q16: i32) {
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
            a_qin[k] = ((a_qout[k] as i32) << (qin - qout)) as i32;
        }
    } else {
        for k in 0..d {
            a_qout[k] = rshift_round(a_qin[k], qin - qout) as i16;
        }
    }
}

/// Inverse prediction gain (Q30), 0 if the filter is unstable.
fn lpc_inverse_pred_gain(a_q12: &[i16], order: usize) -> i32 {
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
        out[k + 1] = out[k - 1].wrapping_shl(1)
            .wrapping_sub(rshift_round64(ftmp as i64 * out[k] as i64, QA) as i32);
        for n in (2..=k).rev() {
            out[n] = out[n].wrapping_add(out[n - 2]).wrapping_sub(rshift_round64(ftmp as i64 * out[n - 1] as i64, QA) as i32);
        }
        out[1] = out[1].wrapping_sub(ftmp);
    }
}

/// silk_NLSF2A: NLSF (Q15) -> monic whitening filter coefficients (Q12).
fn nlsf2a(a_q12: &mut [i16], nlsf: &[i16], d: usize) {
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

// ---------------------------------------------------------------------
// Resampler (silk_resampler: 8/12/16 kHz -> 48 kHz, IIR_FIR)
// ---------------------------------------------------------------------

const RESAMPLER_ORDER_FIR_12: usize = 8;

struct Resampler {
    /// Polyphase FIR taps per table index, ordered to match 8 consecutive
    /// input samples: [f0[0..4], f1[3..0]] with f1 = row 11 - index.
    coefs: [[i16; 8]; 12],
    s_iir: [i32; 6],
    s_fir: [i16; RESAMPLER_ORDER_FIR_12],
    delay_buf: [i16; 96],
    batch_size: usize,
    inv_ratio_q16: i32,
    fs_in_khz: usize,
    fs_out_khz: usize,
    input_delay: usize,
}

impl Resampler {
    fn new(fs_in_hz: i32, fs_out_hz: i32) -> Self {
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

    /// silk_resampler_private_up2_HQ
    fn up2_hq(s: &mut [i32; 6], out: &mut [i16], inp: &[i16]) {
        const C0: [i32; 3] = [1746, 14986, 39083 - 65536];
        const C1: [i32; 3] = [6854, 25769, 55542 - 65536];
        for (k, &x) in inp.iter().enumerate() {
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
            let out1 = s[2].wrapping_add(xx);
            s[2] = out2.wrapping_add(xx);
            out[2 * k] = sat16(rshift_round(out1, 10)) as i16;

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
            let out1 = s[5].wrapping_add(xx);
            s[5] = out2.wrapping_add(xx);
            out[2 * k + 1] = sat16(rshift_round(out1, 10)) as i16;
        }
    }

    /// silk_resampler_private_IIR_FIR; returns the number of samples written.
    fn iir_fir(&mut self, out: &mut [i16], inp: &[i16]) -> usize {
        let mut buf = [0i16; 2 * 160 + RESAMPLER_ORDER_FIR_12];
        buf[..RESAMPLER_ORDER_FIR_12].copy_from_slice(&self.s_fir);
        let mut written = 0usize;
        let mut pos = 0usize;
        let mut n_in;
        loop {
            n_in = (inp.len() - pos).min(self.batch_size);
            Self::up2_hq(
                &mut self.s_iir,
                &mut buf[RESAMPLER_ORDER_FIR_12..RESAMPLER_ORDER_FIR_12 + 2 * n_in],
                &inp[pos..pos + n_in],
            );
            let max_index_q16 = (n_in as i32) << (16 + 1);
            let mut index_q16 = 0i32;
            while index_q16 < max_index_q16 {
                let table_index = smulwb(index_q16 & 0xFFFF, 12) as usize;
                let b: &[i16; 8] = buf[(index_q16 >> 16) as usize..][..8].try_into().unwrap();
                let r = fir8(b, &self.coefs[table_index]);
                out[written] = sat16(rshift_round(r, 15)) as i16;
                written += 1;
                index_q16 = index_q16.wrapping_add(self.inv_ratio_q16);
            }
            pos += n_in;
            if pos < inp.len() {
                buf.copy_within(n_in * 2..n_in * 2 + RESAMPLER_ORDER_FIR_12, 0);
            } else {
                break;
            }
        }
        self.s_fir.copy_from_slice(&buf[n_in * 2..n_in * 2 + RESAMPLER_ORDER_FIR_12]);
        written
    }

    /// silk_resampler: `inp` has `len` samples; returns output sample count.
    fn process(&mut self, out: &mut [i16], inp: &[i16]) -> usize {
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
}

// ---------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct Indices {
    gains: [i8; MAX_NB_SUBFR],
    ltp_index: [i8; MAX_NB_SUBFR],
    nlsf: [i8; MAX_LPC_ORDER + 1],
    lag_index: i16,
    contour_index: i8,
    signal_type: i8,
    quant_offset_type: i8,
    nlsf_interp_coef_q2: i8,
    per_index: i8,
    ltp_scale_index: i8,
    seed: i8,
}

struct Ctrl {
    pitch_l: [i32; MAX_NB_SUBFR],
    gains_q16: [i32; MAX_NB_SUBFR],
    pred_coef_q12: [[i16; MAX_LPC_ORDER]; 2],
    ltp_coef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    ltp_scale_q14: i32,
}

/// A CELT redundancy frame found after the SILK payload: `data[offset..]`.
#[derive(Debug, Clone, Copy)]
pub struct Redundancy {
    pub celt_to_silk: bool,
    pub offset: usize,
}

#[derive(Debug)]
pub enum SilkError {
    /// Stereo, hybrid or other unsupported stream feature.
    Unsupported(&'static str),
    Corrupt,
}

pub struct SilkDecoder {
    // reset state
    prev_gain_q16: i32,
    exc_q14: [i32; MAX_FRAME_LENGTH],
    slpc_q14_buf: [i32; MAX_LPC_ORDER],
    out_buf: [i16; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH],
    lag_prev: i32,
    last_gain_index: i8,
    fs_khz: usize,
    nb_subfr: usize,
    frame_length: usize,
    subfr_length: usize,
    ltp_mem_length: usize,
    lpc_order: usize,
    prev_nlsf_q15: [i16; MAX_LPC_ORDER],
    first_frame_after_reset: bool,
    n_frames_decoded: usize,
    n_frames_per_packet: usize,
    ec_prev_signal_type: i8,
    ec_prev_lag_index: i16,
    vad_flags: [bool; 3],
    lbrr_flag: bool,
    lbrr_flags: [bool; 3],
    resampler: Option<Resampler>,
    indices: Indices,
    prev_signal_type: i8,
    // scratch for LTP
    s_ltp: [i16; MAX_FRAME_LENGTH],
    s_ltp_q15: [i32; 2 * MAX_FRAME_LENGTH],
    // 2-sample buffer carried between frames (stereo-prediction alignment)
    s_mid: [i16; 2],
}

impl Default for SilkDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SilkDecoder {
    pub fn new() -> Self {
        SilkDecoder {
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
            s_mid: [0; 2],
        }
    }

    /// silk_ResetDecoder (also used by silk_InitDecoder).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    fn cb(&self) -> &'static NlsfCb {
        if self.fs_khz == 16 {
            &CB_WB
        } else {
            &CB_NB_MB
        }
    }

    /// silk_decoder_set_fs with an API rate of 48 kHz.
    fn set_fs(&mut self, fs_khz: usize) {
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

    fn pitch_contour_icdf(&self) -> &'static [u8] {
        match (self.fs_khz == 8, self.nb_subfr == MAX_NB_SUBFR) {
            (true, true) => &PITCH_CONTOUR_NB_ICDF,
            (true, false) => &PITCH_CONTOUR_10MS_NB_ICDF,
            (false, true) => &PITCH_CONTOUR_ICDF,
            (false, false) => &PITCH_CONTOUR_10MS_ICDF,
        }
    }

    fn pitch_low_bits_icdf(&self) -> &'static [u8] {
        match self.fs_khz {
            16 => &UNIFORM8_ICDF,
            12 => &UNIFORM6_ICDF,
            _ => &UNIFORM4_ICDF,
        }
    }

    /// silk_decode_indices
    fn decode_indices(&mut self, rd: &mut RangeDecoder, frame_index: usize, decode_lbrr: bool, cond_coding: i32) {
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

        self.indices.nlsf_interp_coef_q2 = if self.nb_subfr == MAX_NB_SUBFR {
            rd.icdf(&NLSF_INTERP_FACTOR_ICDF, 8) as i8
        } else {
            4
        };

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
            self.indices.ltp_scale_index = if cond_coding == CODE_INDEPENDENTLY {
                rd.icdf(&LTPSCALE_ICDF, 8) as i8
            } else {
                0
            };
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
fn decode_pulses(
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

fn lpc_analysis_filter(out: &mut [i16], inp: &[i16], b: &[i16], len: usize, d: usize) {
    for ix in d..len {
        let mut acc = smulbb(inp[ix - 1] as i32, b[0] as i32);
        for j in 1..d {
            acc = acc.wrapping_add(smulbb(inp[ix - 1 - j] as i32, b[j] as i32));
        }
        let o = ((inp[ix] as i32).wrapping_shl(12)).wrapping_sub(acc);
        out[ix] = sat16(rshift_round(o, 12)) as i16;
    }
    out[..d].fill(0);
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

impl SilkDecoder {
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
                nlsf0[i] = (self.prev_nlsf_q15[i] as i32 + ((c * (nlsf[i] as i32 - self.prev_nlsf_q15[i] as i32)) >> 2)) as i16;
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
                if nb == 4 { (&CB_LAGS_STAGE2, 11) } else { (&CB_LAGS_STAGE2_10MS, 3) }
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
        let offset_q10 = QUANTIZATION_OFFSETS_Q10[((signal_type >> 1) as usize) * 2 + self.indices.quant_offset_type as usize] as i32;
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
        let mut lag = 0usize;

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
                        self.s_ltp_q15[s_ltp_buf_idx - i - 1] = smulwb(inv_gain_q31, self.s_ltp[ltp_mem - i - 1] as i32);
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
        decode_pulses(
            rd,
            &mut pulses,
            self.indices.signal_type as usize,
            self.indices.quant_offset_type as usize,
            l,
        );
        self.decode_parameters(&mut ctrl, cond_coding);
        self.decode_core(&mut ctrl, out, &pulses);

        let mv = self.ltp_mem_length - l;
        self.out_buf.copy_within(l..l + mv, 0);
        self.out_buf[mv..mv + l].copy_from_slice(&out[..l]);

        self.prev_signal_type = self.indices.signal_type;
        self.first_frame_after_reset = false;
        self.lag_prev = ctrl.pitch_l[self.nb_subfr - 1];
    }

    /// Decodes one Opus frame (SILK-only, mono). `fs_khz` is the internal rate
    /// (8, 12 or 16), `payload_ms` the frame duration (10, 20, 40 or 60).
    /// Appends `payload_ms * 48` stereo-interleaved samples (mono duplicated).
    /// Decodes all SILK frames of one Opus frame from a shared range decoder
    /// (hybrid and SILK-only), appending interleaved stereo 48 kHz samples.
    pub fn decode_with(
        &mut self,
        rd: &mut RangeDecoder,
        fs_khz: usize,
        payload_ms: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), SilkError> {
        let total = payload_ms * 48;
        let mut decoded = 0usize;
        while decoded < total {
            decoded += self.decode_internal_frame(rd, fs_khz, payload_ms, decoded == 0, out)?;
        }
        Ok(())
    }

    pub fn decode_frame_payload(
        &mut self,
        data: &[u8],
        fs_khz: usize,
        payload_ms: usize,
        out: &mut Vec<f32>,
    ) -> Result<Option<Redundancy>, SilkError> {
        let mut rd = RangeDecoder::new(data);
        let total = payload_ms * 48;
        let mut decoded = 0usize;
        while decoded < total {
            decoded += self.decode_internal_frame(&mut rd, fs_khz, payload_ms, decoded == 0, out)?;
        }
        // Optional 5 ms CELT redundancy frame, appended after the SILK data
        // (encoders add one on both sides of a SILK bandwidth switch).
        let len = data.len() as i32;
        let mut red = None;
        if rd.tell() + 17 <= 8 * len {
            let celt_to_silk = rd.bit_logp(1);
            let red_bytes = len - ((rd.tell() + 7) >> 3);
            // libopus drops the redundancy if the sizes are inconsistent.
            if (len - red_bytes) * 8 >= rd.tell() {
                red = Some(Redundancy { celt_to_silk, offset: (len - red_bytes) as usize });
            }
        }
        Ok(red)
    }

    /// One call of silk_Decode (mono): decodes one 10 or 20 ms SILK frame and
    /// returns the number of 48 kHz samples produced.
    fn decode_internal_frame(
        &mut self,
        rd: &mut RangeDecoder,
        fs_khz: usize,
        payload_ms: usize,
        first: bool,
        out: &mut Vec<f32>,
    ) -> Result<usize, SilkError> {
        if first {
            self.n_frames_decoded = 0;
        }
        if self.n_frames_decoded == 0 {
            let (nfpp, nb_subfr) = match payload_ms {
                10 => (1, 2),
                20 => (1, 4),
                40 => (2, 4),
                60 => (3, 4),
                _ => return Err(SilkError::Corrupt),
            };
            self.n_frames_per_packet = nfpp;
            self.nb_subfr = nb_subfr;
            self.set_fs(fs_khz);

            for i in 0..nfpp {
                self.vad_flags[i] = rd.bit_logp(1);
            }
            self.lbrr_flag = rd.bit_logp(1);
            self.lbrr_flags = [false; 3];
            if self.lbrr_flag {
                if nfpp == 1 {
                    self.lbrr_flags[0] = true;
                } else {
                    let tab: &[u8] = if nfpp == 2 { &LBRR_FLAGS_2_ICDF } else { &LBRR_FLAGS_3_ICDF };
                    let sym = rd.icdf(tab, 8) as u32 + 1;
                    for i in 0..nfpp {
                        self.lbrr_flags[i] = (sym >> i) & 1 != 0;
                    }
                }
            }
            // Regular decoding: parse and discard all LBRR data.
            for i in 0..nfpp {
                if self.lbrr_flags[i] {
                    let mut pulses = [0i16; MAX_FRAME_LENGTH + SHELL_CODEC_FRAME_LENGTH];
                    let cond = if i > 0 && self.lbrr_flags[i - 1] { CODE_CONDITIONALLY } else { CODE_INDEPENDENTLY };
                    self.decode_indices(rd, i, true, cond);
                    decode_pulses(
                        rd,
                        &mut pulses,
                        self.indices.signal_type as usize,
                        self.indices.quant_offset_type as usize,
                        self.frame_length,
                    );
                }
            }
        }

        let cond = if self.n_frames_decoded == 0 { CODE_INDEPENDENTLY } else { CODE_CONDITIONALLY };
        let n = self.frame_length;
        let mut tmp = [0i16; MAX_FRAME_LENGTH + 2];
        self.decode_frame(rd, &mut tmp[2..2 + n], cond);
        self.n_frames_decoded += 1;

        // One-sample delay line shared with the stereo path (sMid buffering).
        tmp[0] = self.s_mid[0];
        tmp[1] = self.s_mid[1];
        self.s_mid = [tmp[n], tmp[n + 1]];

        let n_out = n * 48 / fs_khz;
        let mut pcm = [0i16; 960];
        let rs = self.resampler.as_mut().unwrap();
        let produced = rs.process(&mut pcm[..n_out], &tmp[1..1 + n]);
        debug_assert_eq!(produced, n_out);
        const S: f32 = 1.0 / 32768.0;
        for &s in &pcm[..n_out] {
            let v = s as f32 * S;
            out.push(v);
            out.push(v);
        }
        Ok(n_out)
    }
}
