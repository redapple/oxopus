//! Integer signal-processing kernels of the fixed-point SILK analysis: libopus
//! `silk/fixed/{apply_sine_window,autocorr,schur64,k2a_Q16,warped_autocorrelation}_FIX.c`,
//! `silk/inner_prod_aligned.c`, `silk_inner_prod16_c`, and the fixed-point `_celt_autocorr` /
//! `celt_pitch_xcorr_c` of `celt/` that `silk_autocorr` and Burg call. All exact integer code:
//! the C sums wrap modulo 2^32 where they overflow, so order does not matter for int32 sums.

use crate::silk::fixed::{div32_varq, rshift_round, smlaww, smlawb, smmul, smulwb};

/// `SILK_MAX_ORDER_LPC`.
const SILK_MAX_ORDER_LPC: usize = 24;
const QC: i32 = 10;
const QS: i32 = 13;

/// `silk_CLZ64`.
#[inline]
pub(crate) fn clz64(x: i64) -> i32 {
    x.leading_zeros() as i32
}

/// `EC_ILOG`: 1 + floor(log2(x)) for x > 0, 0 for 0.
#[inline]
fn ec_ilog(x: i32) -> i32 {
    32 - (x as u32).leading_zeros() as i32
}

/// `silk_inner_prod16_c`: 64-bit sum of products.
#[inline]
pub(crate) fn inner_prod16(a: &[i16], b: &[i16], len: usize) -> i64 {
    // integer sums: any order gives the same value; i32 products, i64 lanes
    let (a, b) = (&a[..len], &b[..len]);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; the chunks are 8 samples of `a` and `b`.
    unsafe {
        use std::arch::aarch64::*;
        let (ca, ra) = a.as_chunks::<8>();
        let (cb, rb) = b.as_chunks::<8>();
        let (mut lo, mut hi) = (vdupq_n_s64(0), vdupq_n_s64(0));
        for (x, y) in ca.iter().zip(cb) {
            let (x, y) = (vld1q_s16(x.as_ptr()), vld1q_s16(y.as_ptr()));
            lo = vpadalq_s32(lo, vmull_s16(vget_low_s16(x), vget_low_s16(y)));
            hi = vpadalq_s32(hi, vmull_high_s16(x, y));
        }
        let mut s = vaddvq_s64(vaddq_s64(lo, hi));
        for (x, y) in ra.iter().zip(rb) {
            s += (*x as i32 * *y as i32) as i64;
        }
        s
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut acc = [0i64; 8];
        let (ca, ra) = a.as_chunks::<8>();
        let (cb, rb) = b.as_chunks::<8>();
        for (x, y) in ca.iter().zip(cb) {
            for l in 0..8 {
                acc[l] += (x[l] as i32 * y[l] as i32) as i64;
            }
        }
        let mut s: i64 = acc.iter().sum();
        for (x, y) in ra.iter().zip(rb) {
            s += (*x as i32 * *y as i32) as i64;
        }
        s
    }
}

/// `silk_inner_prod_aligned`: 32-bit (wrapping) sum of products.
#[inline]
pub(crate) fn inner_prod_aligned(a: &[i16], b: &[i16], len: usize) -> i32 {
    let (a, b) = (&a[..len], &b[..len]);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; the chunks are 8 samples of `a` and `b`. SMLAL wraps
    // in 32 bits like the scalar sum.
    unsafe {
        use std::arch::aarch64::*;
        let (ca, ra) = a.as_chunks::<8>();
        let (cb, rb) = b.as_chunks::<8>();
        let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
        for (x, y) in ca.iter().zip(cb) {
            let (x, y) = (vld1q_s16(x.as_ptr()), vld1q_s16(y.as_ptr()));
            lo = vmlal_s16(lo, vget_low_s16(x), vget_low_s16(y));
            hi = vmlal_high_s16(hi, x, y);
        }
        let s = vaddvq_s32(vaddq_s32(lo, hi));
        ra.iter().zip(rb).fold(s, |s, (&x, &y)| s.wrapping_add(x as i32 * y as i32))
    }
    #[cfg(not(target_arch = "aarch64"))]
    a.iter().zip(b).fold(0i32, |s, (&x, &y)| s.wrapping_add(x as i32 * y as i32))
}

/// Fixed-point `celt_pitch_xcorr_c`: `xcorr[i] = sum_j x[j] * y[i + j]` for `i < max_pitch`,
/// in wrapping int32 (the C kernel's lane order only reorders integer additions).
pub(crate) fn pitch_xcorr(x: &[i16], y: &[i16], xcorr: &mut [i32], len: usize, max_pitch: usize) {
    for i in 0..max_pitch {
        xcorr[i] = inner_prod_aligned(&x[..len], &y[i..i + len], len);
    }
}

/// `silk_apply_sine_window` (fixed): window types 1 (0 to pi/2) and 2 (pi/2 to pi),
/// `length` a multiple of 4 in 16..=120.
pub(crate) fn apply_sine_window(px_win: &mut [i16], px: &[i16], win_type: i32, length: usize) {
    const FREQ_TABLE_Q16: [i16; 27] = [
        12111, 9804, 8235, 7100, 6239, 5565, 5022, 4575, 4202, 3885, 3612, 3375, 3167, 2984, 2820, 2674, 2542, 2422,
        2313, 2214, 2123, 2038, 1961, 1889, 1822, 1760, 1702,
    ];
    debug_assert!(win_type == 1 || win_type == 2);
    debug_assert!((16..=120).contains(&length) && length & 3 == 0);
    let f_q16 = FREQ_TABLE_Q16[(length >> 2) - 4] as i32;
    let c_q16 = smulwb(f_q16, -f_q16);
    let (mut s0_q16, mut s1_q16) = if win_type == 1 {
        (0i32, f_q16 + (length as i32 >> 3))
    } else {
        (1i32 << 16, (1i32 << 16) + (c_q16 >> 1) + (length as i32 >> 4))
    };
    let mut k = 0;
    while k < length {
        px_win[k] = smulwb((s0_q16 + s1_q16) >> 1, px[k] as i32) as i16;
        px_win[k + 1] = smulwb(s1_q16, px[k + 1] as i32) as i16;
        s0_q16 = smulwb(s1_q16, c_q16) + (s1_q16 << 1) - s0_q16 + 1;
        s0_q16 = s0_q16.min(1 << 16);
        px_win[k + 2] = smulwb((s0_q16 + s1_q16) >> 1, px[k + 2] as i32) as i16;
        px_win[k + 3] = smulwb(s0_q16, px[k + 3] as i32) as i16;
        s1_q16 = smulwb(s0_q16, c_q16) + (s0_q16 << 1) - s1_q16;
        s1_q16 = s1_q16.min(1 << 16);
        k += 4;
    }
}

/// `silk_autocorr` (fixed): `_celt_autocorr` without window over `x`; returns the scale.
/// `results` gets `min(x.len(), count)` values.
pub(crate) fn autocorr(results: &mut [i32], x: &[i16], count: usize) -> i32 {
    let n = x.len();
    let lag = count.min(n) - 1;
    let fast_n = n - lag;
    // scale the signal down so that ac[0] fits
    let ac0_shift = ec_ilog((n + (n >> 4)) as i32) - 1;
    let mut ac0 = 1i32.wrapping_add((n as i32) << 7);
    if n & 1 != 0 {
        ac0 = ac0.wrapping_add((x[0] as i32 * x[0] as i32) >> ac0_shift);
    }
    let mut i = n & 1;
    while i < n {
        ac0 = ac0.wrapping_add((x[i] as i32 * x[i] as i32) >> ac0_shift);
        ac0 = ac0.wrapping_add((x[i + 1] as i32 * x[i + 1] as i32) >> ac0_shift);
        i += 2;
    }
    ac0 = ac0.wrapping_add(ac0 >> 7);
    let mut shift = (ec_ilog(ac0) - 1 - 30 + ac0_shift + 1) / 2;
    let mut xx = [0i16; 1024];
    assert!(n <= xx.len());
    let xs: &[i16] = if shift > 0 {
        for i in 0..n {
            xx[i] = ((x[i] as i32 + (1 << (shift - 1))) >> shift) as i16;
        }
        &xx[..n]
    } else {
        shift = 0;
        x
    };
    pitch_xcorr(xs, xs, results, fast_n, lag + 1);
    for k in 0..=lag {
        let mut d = 0i32;
        for i in k + fast_n..n {
            d = d.wrapping_add(xs[i] as i32 * xs[i - k] as i32);
        }
        results[k] = results[k].wrapping_add(d);
    }
    shift *= 2;
    if shift <= 0 {
        results[0] = results[0].wrapping_add(1i32 << -shift);
    }
    if results[0] < 268_435_456 {
        let shift2 = 29 - ec_ilog(results[0]);
        for r in &mut results[..=lag] {
            *r = r.wrapping_shl(shift2 as u32);
        }
        shift -= shift2;
    } else if results[0] >= 536_870_912 {
        let shift2 = if results[0] >= 1_073_741_824 { 2 } else { 1 };
        for r in &mut results[..=lag] {
            *r >>= shift2;
        }
        shift += shift2;
    }
    shift
}

/// `silk_warped_autocorrelation_FIX_c`: correlations `corr[..=order]` on a warped frequency
/// axis; returns the scale. `order` even, at most `MAX_SHAPE_LPC_ORDER`.
pub(crate) fn warped_autocorrelation(corr: &mut [i32], input: &[i16], warping_q16: i32, order: usize) -> i32 {
    debug_assert!(order & 1 == 0);
    #[cfg(target_arch = "aarch64")]
    if order >= 6 && input.len() <= 240 && crate::arch::cpu::neon() {
        // SAFETY: NEON is baseline on aarch64; the kernel asserts its bounds.
        return unsafe { super::neon::warped_autocorrelation(corr, input, warping_q16, order) };
    }
    warped_autocorrelation_body(corr, input, warping_q16, order)
}

#[inline(always)]
pub(crate) fn warped_autocorrelation_body(corr: &mut [i32], input: &[i16], warping_q16: i32, order: usize) -> i32 {
    assert!(order <= super::super::state::MAX_SHAPE_LPC_ORDER);
    let mut state = [0i32; super::super::state::MAX_SHAPE_LPC_ORDER + 1];
    let mut corr_qc = [0i64; super::super::state::MAX_SHAPE_LPC_ORDER + 1];
    const SH: i32 = 2 * QS - QC;
    for &x in input {
        let mut tmp1 = (x as i32) << QS;
        let mut i = 0;
        while i < order {
            let tmp2 = smlawb(state[i], state[i + 1].wrapping_sub(tmp1), warping_q16);
            state[i] = tmp1;
            corr_qc[i] += (tmp1 as i64 * state[0] as i64) >> SH;
            tmp1 = smlawb(state[i + 1], state[i + 2].wrapping_sub(tmp2), warping_q16);
            state[i + 1] = tmp2;
            corr_qc[i + 1] += (tmp2 as i64 * state[0] as i64) >> SH;
            i += 2;
        }
        state[order] = tmp1;
        corr_qc[order] += (tmp1 as i64 * state[0] as i64) >> SH;
    }
    let lsh = (clz64(corr_qc[0]) - 35).clamp(-12 - QC, 30 - QC);
    if lsh >= 0 {
        for i in 0..=order {
            corr[i] = (corr_qc[i] << lsh) as i32;
        }
    } else {
        for i in 0..=order {
            corr[i] = (corr_qc[i] >> -lsh) as i32;
        }
    }
    -(QC + lsh)
}

/// `silk_schur64`: reflection coefficients (Q16) from `c[..=order]`; returns the residual
/// energy.
pub(crate) fn schur64(rc_q16: &mut [i32], c: &[i32], order: usize) -> i32 {
    if c[0] <= 0 {
        rc_q16[..order].fill(0);
        return 0;
    }
    let mut cc = [[0i32; 2]; SILK_MAX_ORDER_LPC + 1];
    for k in 0..=order {
        cc[k] = [c[k], c[k]];
    }
    let mut k = 0;
    while k < order {
        if cc[k + 1][0].wrapping_abs() >= cc[0][1] {
            rc_q16[k] = if cc[k + 1][0] > 0 { -64881 } else { 64881 }; // SILK_FIX_CONST(.99f, 16)
            k += 1;
            break;
        }
        let rc_tmp_q31 = div32_varq(cc[k + 1][0].wrapping_neg(), cc[0][1], 31);
        rc_q16[k] = rshift_round(rc_tmp_q31, 15);
        for n in 0..order - k {
            let t1 = cc[n + k + 1][0];
            let t2 = cc[n][1];
            cc[n + k + 1][0] = t1.wrapping_add(smmul(t2.wrapping_shl(1), rc_tmp_q31));
            cc[n][1] = t2.wrapping_add(smmul(t1.wrapping_shl(1), rc_tmp_q31));
        }
        k += 1;
    }
    rc_q16[k..order].fill(0);
    cc[0][1].max(1)
}

/// `silk_k2a_Q16`: step-up from reflection (Q16) to prediction coefficients (Q24).
pub(crate) fn k2a_q16(a_q24: &mut [i32], rc_q16: &[i32], order: usize) {
    for k in 0..order {
        let rc = rc_q16[k];
        for n in 0..(k + 1) >> 1 {
            let t1 = a_q24[n];
            let t2 = a_q24[k - n - 1];
            a_q24[n] = smlaww(t1, t2, rc);
            a_q24[k - n - 1] = smlaww(t2, t1, rc);
        }
        a_q24[k] = rc.wrapping_shl(8).wrapping_neg();
    }
}

/// `silk_schur`: reflection coefficients (Q15) from `c[..=order]`; returns the residual
/// energy.
pub(crate) fn schur(rc_q15: &mut [i16], c: &[i32], order: usize) -> i32 {
    let mut cc = [[0i32; 2]; SILK_MAX_ORDER_LPC + 1];
    let lz = crate::silk::fixed::clz32(c[0]);
    for k in 0..=order {
        let v = if lz < 2 {
            c[k] >> 1
        } else if lz > 2 {
            c[k].wrapping_shl((lz - 2) as u32)
        } else {
            c[k]
        };
        cc[k] = [v, v];
    }
    let mut k = 0;
    while k < order {
        if cc[k + 1][0].wrapping_abs() >= cc[0][1] {
            rc_q15[k] = if cc[k + 1][0] > 0 { -32440 } else { 32440 }; // SILK_FIX_CONST(.99f, 15)
            k += 1;
            break;
        }
        let rc_tmp_q15 = crate::silk::fixed::sat16(-(cc[k + 1][0] / (cc[0][1] >> 15).max(1)));
        rc_q15[k] = rc_tmp_q15 as i16;
        for n in 0..order - k {
            let t1 = cc[n + k + 1][0];
            let t2 = cc[n][1];
            cc[n + k + 1][0] = smlawb(t1, t2.wrapping_shl(1), rc_tmp_q15);
            cc[n][1] = smlawb(t2, t1.wrapping_shl(1), rc_tmp_q15);
        }
        k += 1;
    }
    rc_q15[k..order].fill(0);
    cc[0][1].max(1)
}

/// `silk_k2a`: step-up from reflection (Q15) to prediction coefficients (Q24).
pub(crate) fn k2a(a_q24: &mut [i32], rc_q15: &[i16], order: usize) {
    for k in 0..order {
        let rc = rc_q15[k] as i32;
        for n in 0..(k + 1) >> 1 {
            let t1 = a_q24[n];
            let t2 = a_q24[k - n - 1];
            a_q24[n] = smlawb(t1, t2.wrapping_shl(1), rc);
            a_q24[k - n - 1] = smlawb(t2, t1.wrapping_shl(1), rc);
        }
        a_q24[k] = -(rc << 9);
    }
}
