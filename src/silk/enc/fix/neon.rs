//! NEON kernels of the fixed-point SILK analysis, ported from libopus
//! `silk/fixed/arm/warped_autocorrelation_FIX_neon_intr.c`. Integer code: libopus checks it
//! against the C version (`OPUS_CHECK_ASM`), and `silk_unit.sh --fix wac` checks this port
//! against `sigproc::warped_autocorrelation_body` under qemu.

use core::arch::aarch64::*;

const QC: i32 = 10;
const QS: i32 = 13;
const MAX_ORDER: usize = crate::silk::enc::state::MAX_SHAPE_LPC_ORDER;
/// Longest input: the noise-shaping window (15 ms at 16 kHz).
const MAX_LEN: usize = 15 * 16;

/// `calc_corr`: `corr_qc[offset..offset + 4] += (state * input_qs[offset..offset + 4]) >> (2 QS - QC)`.
#[inline(always)]
unsafe fn calc_corr(input_qs: *const i32, corr_qc: *mut i64, offset: usize, state: int32x4_t) {
    let inp = vld1q_s32(input_qs.add(offset));
    let mut c0 = vld1q_s64(corr_qc.add(offset));
    let mut c1 = vld1q_s64(corr_qc.add(offset + 2));
    let t0 = vmull_s32(vget_low_s32(state), vget_low_s32(inp));
    let t1 = vmull_s32(vget_high_s32(state), vget_high_s32(inp));
    c0 = vsraq_n_s64::<{ 2 * QS - QC }>(c0, t0);
    c1 = vsraq_n_s64::<{ 2 * QS - QC }>(c1, t1);
    vst1q_s64(corr_qc.add(offset), c0);
    vst1q_s64(corr_qc.add(offset + 2), c1);
}

/// `calc_state`: `s1_1 + (s0 - s0_1) * warping` (`vqdmulhq_s32` with `warping_Q16 << 15`).
#[inline(always)]
unsafe fn calc_state(s0: int32x4_t, s0_1: int32x4_t, s1_1: int32x4_t, w: int32x4_t) -> int32x4_t {
    vaddq_s32(s1_1, vqdmulhq_s32(vsubq_s32(s0, s0_1), w))
}

/// `silk_warped_autocorrelation_FIX_neon` for `6 <= order <= 24` (even) and
/// `length <= MAX_LEN`; returns the scale.
///
/// # Safety
/// NEON is baseline on aarch64; the bounds above are asserted.
pub(crate) unsafe fn warped_autocorrelation(corr: &mut [i32], input: &[i16], warping_q16: i32, order: usize) -> i32 {
    let length = input.len();
    assert!((6..=MAX_ORDER).contains(&order) && order & 1 == 0 && length <= MAX_LEN && corr.len() > order);
    let mut corr_qc = [0i64; MAX_ORDER + 1]; // in reverse order
    let order_t = (order + 3) & !3;
    // input in Q(QS), with MAX_ORDER zeros before and 28 after (for the 4-wide loads)
    let mut input_qst = [0i32; MAX_ORDER + MAX_LEN + 28];
    for (d, &s) in input_qst[MAX_ORDER..MAX_ORDER + length].iter_mut().zip(input) {
        *d = (s as i32) << QS;
    }
    let input_qs = input_qst.as_ptr().add(MAX_ORDER - order_t);
    let cq = corr_qc.as_mut_ptr();
    let w = vdupq_n_s32(warping_q16 << 15);
    let mut state = [0i32; MAX_LEN + MAX_ORDER + 4];
    let sp = state.as_mut_ptr();
    let total = length + order;
    // 8 taps of all inputs per pass; the first pass reads the input, later ones the state
    let mut inp: *const i32 = input_qs.add(order_t);
    let mut o = order_t;
    let z = vdupq_n_s32(0);
    loop {
        let (mut s00, mut s01, mut s10, mut s11) = (z, z, z, z);
        for n in 0..total {
            calc_corr(input_qs.add(n), cq, o - 8, s00);
            calc_corr(input_qs.add(n), cq, o - 4, s01);
            let next = vld1q_s32(inp.add(n));
            vst1q_lane_s32::<0>(sp.add(n), s00);
            let s20 = vextq_s32::<1>(s00, s01);
            let s21 = vextq_s32::<1>(s01, next);
            s00 = calc_state(s00, s20, s10, w);
            s01 = calc_state(s01, s21, s11, w);
            s10 = s20;
            s11 = s21;
        }
        inp = sp;
        o -= 8;
        if o <= 4 {
            break;
        }
    }
    if o != 0 {
        // the last 4 taps of all inputs
        let (mut s00, mut s10) = (z, z);
        let mut ip = input_qs;
        let mut st = sp;
        for _ in 0..total {
            calc_corr(ip, cq, 0, s00);
            let next = vld1q_s32(st);
            vst1q_lane_s32::<0>(st, s00);
            let s20 = vextq_s32::<1>(s00, next);
            s00 = calc_state(s00, s20, s10, w);
            s10 = s20;
            ip = ip.add(1);
            st = st.add(1);
        }
    }
    // energy term
    let mut t64 = vdupq_n_s64(0);
    let mut n = 0;
    while n + 8 <= length {
        // libopus sums the two squares in int32 first (vmlal_s16), which wraps when both are
        // -32768 and then differs from its C version; widen each square on its own instead
        let v = vld1q_s16(input.as_ptr().add(n));
        let lo = vmull_s16(vget_low_s16(v), vget_low_s16(v));
        let hi = vmull_s16(vget_high_s16(v), vget_high_s16(v));
        t64 = vaddw_s32(t64, vget_low_s32(lo));
        t64 = vaddw_s32(t64, vget_high_s32(lo));
        t64 = vaddw_s32(t64, vget_low_s32(hi));
        t64 = vaddw_s32(t64, vget_high_s32(hi));
        n += 8;
    }
    let mut corr_qc_order_t = vget_lane_s64::<0>(vadd_s64(vget_low_s64(t64), vget_high_s64(t64)));
    for &v in &input[n..] {
        corr_qc_order_t += v as i64 * v as i64;
    }
    corr_qc_order_t <<= QC;
    corr_qc[order_t] = corr_qc_order_t;
    let ct = order_t - order; // corr_QCT = corr_QC + orderT - order
    let lsh = (super::sigproc::clz64(corr_qc_order_t) - 35).clamp(-12 - QC, 30 - QC);
    let lshv = vdupq_n_s64(lsh as i64);
    let mut i = 0;
    while i + 3 <= order {
        let c0 = vshlq_s64(vld1q_s64(corr_qc.as_ptr().add(ct + i)), lshv);
        let c1 = vshlq_s64(vld1q_s64(corr_qc.as_ptr().add(ct + i + 2)), lshv);
        let v = vrev64q_s32(vcombine_s32(vmovn_s64(c1), vmovn_s64(c0)));
        vst1q_s32(corr.as_mut_ptr().add(order - i - 3), v);
        i += 4;
    }
    for i in i..=order {
        let v = corr_qc[ct + i];
        corr[order - i] = if lsh >= 0 { (v << lsh) as i32 } else { (v >> -lsh) as i32 };
    }
    -(QC + lsh)
}
