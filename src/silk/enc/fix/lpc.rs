//! `silk/fixed/burg_modified_FIX.c` and `silk/fixed/find_LPC_FIX.c`: the short-term
//! predictor of the fixed-point build (Burg's method in integers, NLSF interpolation search).

use super::sigproc::{clz64, inner_prod16, inner_prod_aligned, pitch_xcorr};
use crate::silk::decoder::lpc_analysis_filter;
use crate::silk::define::{MAX_LPC_ORDER, MAX_NB_SUBFR};
use crate::silk::enc::pred::{a2nlsf, interpolate};
use crate::silk::enc::sigproc::sqrt_approx;
use crate::silk::enc::state::EncState;
use crate::silk::enc::stereo::sum_sqr_shift;
use crate::silk::fixed::{clz32, div32_varq, rshift_round, smlawb, smlaww, smmul};
use crate::silk::nlsf::nlsf2a;

const SILK_MAX_ORDER_LPC: usize = 24;
const MAX_FRAME_SIZE: usize = 384;
const QA: i32 = 25;
const N_BITS_HEAD_ROOM: i32 = 3;
const MIN_RSHIFTS: i32 = -16;
const MAX_RSHIFTS: i32 = 32 - QA;
/// `SILK_FIX_CONST( FIND_LPC_COND_FAC, 32 )`.
const FIND_LPC_COND_FAC_Q32: i32 = 42950;

/// `silk_ADD_LSHIFT32`.
#[inline(always)]
fn add_lshift(a: i32, b: i32, s: i32) -> i32 {
    a.wrapping_add(b.wrapping_shl(s as u32))
}

/// `silk_burg_modified_c`: prediction coefficients `a_q16[..d]` of `x` (`nb_subfr` blocks of
/// `subfr_length` samples, each with its `d` preceding samples); returns
/// `(res_nrg, res_nrg_q)`.
pub(crate) fn burg_modified(
    a_q16: &mut [i32],
    x: &[i16],
    min_inv_gain_q30: i32,
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
) -> (i32, i32) {
    assert!(subfr_length * nb_subfr <= MAX_FRAME_SIZE);
    let mut c_first_row = [0i32; SILK_MAX_ORDER_LPC];
    let mut c_last_row = [0i32; SILK_MAX_ORDER_LPC];
    let mut af_qa = [0i32; SILK_MAX_ORDER_LPC];
    let mut caf = [0i32; SILK_MAX_ORDER_LPC + 1];
    let mut cab = [0i32; SILK_MAX_ORDER_LPC + 1];
    let mut xcorr = [0i32; SILK_MAX_ORDER_LPC];

    // autocorrelations, added over subframes
    let c0_64 = inner_prod16(x, x, subfr_length * nb_subfr);
    let lz = clz64(c0_64);
    let rshifts = (32 + 1 + N_BITS_HEAD_ROOM - lz).clamp(MIN_RSHIFTS, MAX_RSHIFTS);
    let mut c0 = if rshifts > 0 { (c0_64 >> rshifts) as i32 } else { (c0_64 as i32).wrapping_shl((-rshifts) as u32) };
    if rshifts > 0 {
        for s in 0..nb_subfr {
            let xp = &x[s * subfr_length..];
            for n in 1..d + 1 {
                c_first_row[n - 1] = c_first_row[n - 1]
                    .wrapping_add((inner_prod16(xp, &xp[n..], subfr_length - n) >> rshifts) as i32);
            }
        }
    } else {
        for s in 0..nb_subfr {
            let xp = &x[s * subfr_length..];
            pitch_xcorr(xp, &xp[1..], &mut xcorr, subfr_length - d, d);
            for n in 1..d + 1 {
                let mut dd = 0i32;
                for i in n + subfr_length - d..subfr_length {
                    dd = dd.wrapping_add(xp[i] as i32 * xp[i - n] as i32);
                }
                xcorr[n - 1] = xcorr[n - 1].wrapping_add(dd);
            }
            for n in 1..d + 1 {
                c_first_row[n - 1] = c_first_row[n - 1].wrapping_add(xcorr[n - 1].wrapping_shl((-rshifts) as u32));
            }
        }
    }
    c_last_row.copy_from_slice(&c_first_row);

    let c0_init = c0.wrapping_add(smmul(FIND_LPC_COND_FAC_Q32, c0)).wrapping_add(1);
    caf[0] = c0_init;
    cab[0] = c0_init;
    let mut inv_gain_q30 = 1i32 << 30;
    let mut reached_max_gain = false;
    let mut rc_q31;
    #[cfg(target_arch = "aarch64")]
    let padded = neon::Padded::new(x, subfr_length, nb_subfr);
    for n in 0..d {
        // update the first and last rows of the correlation matrix, C * Af and C * flipud(Af)
        #[cfg(target_arch = "aarch64")]
        let vector_step = padded.is_some();
        #[cfg(not(target_arch = "aarch64"))]
        let vector_step = false;
        if vector_step {
            #[cfg(target_arch = "aarch64")]
            padded.as_ref().unwrap().step(&mut c_first_row, &mut c_last_row, &mut caf, &mut cab, &af_qa, n, rshifts);
        } else if rshifts > -2 {
            for s in 0..nb_subfr {
                let xp = &x[s * subfr_length..];
                let x1 = (xp[n] as i32).wrapping_shl((16 - rshifts) as u32).wrapping_neg();
                let x2 = (xp[subfr_length - n - 1] as i32).wrapping_shl((16 - rshifts) as u32).wrapping_neg();
                let mut tmp1 = (xp[n] as i32) << (QA - 16);
                let mut tmp2 = (xp[subfr_length - n - 1] as i32) << (QA - 16);
                // k = 0..n: xp[n - k - 1] runs down, xp[subfr_length - n + k] up
                let head = xp[..n].iter().rev();
                let tail = &xp[subfr_length - n..subfr_length];
                for ((((cf, cl), &af), &h), &t) in
                    c_first_row[..n].iter_mut().zip(&mut c_last_row[..n]).zip(&af_qa[..n]).zip(head).zip(tail)
                {
                    *cf = smlawb(*cf, x1, h as i32);
                    *cl = smlawb(*cl, x2, t as i32);
                    tmp1 = smlawb(tmp1, af, h as i32);
                    tmp2 = smlawb(tmp2, af, t as i32);
                }
                tmp1 = tmp1.wrapping_neg().wrapping_shl((32 - QA - rshifts) as u32);
                tmp2 = tmp2.wrapping_neg().wrapping_shl((32 - QA - rshifts) as u32);
                // k = 0..=n: xp[n - k] down, xp[subfr_length - n + k - 1] up
                let head = xp[..=n].iter().rev();
                let tail = &xp[subfr_length - n - 1..subfr_length];
                for (((f, b), &h), &t) in caf[..=n].iter_mut().zip(&mut cab[..=n]).zip(head).zip(tail) {
                    *f = smlawb(*f, tmp1, h as i32);
                    *b = smlawb(*b, tmp2, t as i32);
                }
            }
        } else {
            for s in 0..nb_subfr {
                let xp = &x[s * subfr_length..];
                let x1 = ((xp[n] as i32).wrapping_shl((-rshifts) as u32)).wrapping_neg();
                let x2 = ((xp[subfr_length - n - 1] as i32).wrapping_shl((-rshifts) as u32)).wrapping_neg();
                let mut tmp1 = (xp[n] as i32).wrapping_shl(17);
                let mut tmp2 = (xp[subfr_length - n - 1] as i32).wrapping_shl(17);
                for k in 0..n {
                    c_first_row[k] = c_first_row[k].wrapping_add(x1.wrapping_mul(xp[n - k - 1] as i32));
                    c_last_row[k] = c_last_row[k].wrapping_add(x2.wrapping_mul(xp[subfr_length - n + k] as i32));
                    let atmp1 = rshift_round(af_qa[k], (QA - 17) as u32);
                    tmp1 = tmp1.wrapping_add((xp[n - k - 1] as i32).wrapping_mul(atmp1));
                    tmp2 = tmp2.wrapping_add((xp[subfr_length - n + k] as i32).wrapping_mul(atmp1));
                }
                tmp1 = tmp1.wrapping_neg();
                tmp2 = tmp2.wrapping_neg();
                for k in 0..=n {
                    caf[k] = smlaww(caf[k], tmp1, (xp[n - k] as i32).wrapping_shl((-rshifts - 1) as u32));
                    cab[k] = smlaww(
                        cab[k],
                        tmp2,
                        (xp[subfr_length - n + k - 1] as i32).wrapping_shl((-rshifts - 1) as u32),
                    );
                }
            }
        }

        // nominator and denominator of the next reflection coefficient
        let mut tmp1 = c_first_row[n];
        let mut tmp2 = c_last_row[n];
        let mut num = 0i32;
        let mut nrg = cab[0].wrapping_add(caf[0]);
        for k in 0..n {
            let atmp_qa = af_qa[k];
            let lz = (clz32(atmp_qa.wrapping_abs()) - 1).min(32 - QA);
            let atmp1 = atmp_qa.wrapping_shl(lz as u32);
            let sh = 32 - QA - lz;
            tmp1 = add_lshift(tmp1, smmul(c_last_row[n - k - 1], atmp1), sh);
            tmp2 = add_lshift(tmp2, smmul(c_first_row[n - k - 1], atmp1), sh);
            num = add_lshift(num, smmul(cab[n - k], atmp1), sh);
            nrg = add_lshift(nrg, smmul(cab[k + 1].wrapping_add(caf[k + 1]), atmp1), sh);
        }
        caf[n + 1] = tmp1;
        cab[n + 1] = tmp2;
        num = num.wrapping_add(tmp2);
        num = num.wrapping_neg().wrapping_shl(1);

        rc_q31 = if num.wrapping_abs() < nrg {
            div32_varq(num, nrg, 31)
        } else if num > 0 {
            i32::MAX
        } else {
            i32::MIN
        };

        // inverse prediction gain
        let t = (1i32 << 30).wrapping_sub(smmul(rc_q31, rc_q31));
        let t = smmul(inv_gain_q30, t).wrapping_shl(2);
        if t <= min_inv_gain_q30 {
            // max prediction gain exceeded: hit it exactly
            let t2 = (1i32 << 30).wrapping_sub(div32_varq(min_inv_gain_q30, inv_gain_q30, 30));
            rc_q31 = sqrt_approx(t2);
            if rc_q31 > 0 {
                // Newton-Raphson iteration
                rc_q31 = (rc_q31 + t2 / rc_q31) >> 1;
                rc_q31 = rc_q31.wrapping_shl(16);
                if num < 0 {
                    rc_q31 = rc_q31.wrapping_neg();
                }
            }
            inv_gain_q30 = min_inv_gain_q30;
            reached_max_gain = true;
        } else {
            inv_gain_q30 = t;
        }

        // AR coefficients
        for k in 0..(n + 1) >> 1 {
            let t1 = af_qa[k];
            let t2 = af_qa[n - k - 1];
            af_qa[k] = add_lshift(t1, smmul(t2, rc_q31), 1);
            af_qa[n - k - 1] = add_lshift(t2, smmul(t1, rc_q31), 1);
        }
        af_qa[n] = rc_q31 >> (31 - QA);

        if reached_max_gain {
            af_qa[n + 1..d].fill(0);
            break;
        }

        // C * Af and C * Ab
        for k in 0..=n + 1 {
            let t1 = caf[k];
            let t2 = cab[n + 1 - k];
            caf[k] = add_lshift(t1, smmul(t2, rc_q31), 1);
            cab[n + 1 - k] = add_lshift(t2, smmul(t1, rc_q31), 1);
        }
    }

    if reached_max_gain {
        for k in 0..d {
            a_q16[k] = rshift_round(af_qa[k], (QA - 16) as u32).wrapping_neg();
        }
        // subtract the energy of the preceding samples from C0
        if rshifts > 0 {
            for s in 0..nb_subfr {
                let xp = &x[s * subfr_length..];
                c0 = c0.wrapping_sub((inner_prod16(xp, xp, d) >> rshifts) as i32);
            }
        } else {
            for s in 0..nb_subfr {
                let xp = &x[s * subfr_length..];
                c0 = c0.wrapping_sub(inner_prod_aligned(xp, xp, d).wrapping_shl((-rshifts) as u32));
            }
        }
        (smmul(inv_gain_q30, c0).wrapping_shl(2), -rshifts)
    } else {
        let mut nrg = caf[0];
        let mut tmp1 = 1i32 << 16;
        for k in 0..d {
            let atmp1 = rshift_round(af_qa[k], (QA - 16) as u32);
            nrg = smlaww(nrg, caf[k + 1], atmp1);
            tmp1 = smlaww(tmp1, atmp1, atmp1);
            a_q16[k] = atmp1.wrapping_neg();
        }
        (smlaww(nrg, smmul(FIND_LPC_COND_FAC_Q32, c0), tmp1.wrapping_neg()), -rshifts)
    }
}

/// `silk_find_LPC_FIX`: NLSFs of the frame `x` (`nb_subfr` blocks of `subfr_length +
/// predict_lpc_order` samples), with the search over NLSF interpolation factors.
pub(crate) fn find_lpc(st: &mut EncState, nlsf_q15: &mut [i16], x: &[i16], min_inv_gain_q30: i32) {
    let order = st.predict_lpc_order;
    let subfr_length = st.subfr_length + order;
    let mut a_q16 = [0i32; MAX_LPC_ORDER];
    st.indices.nlsf_interp_coef_q2 = 4;
    let (mut res_nrg, mut res_nrg_q) = burg_modified(&mut a_q16, x, min_inv_gain_q30, subfr_length, st.nb_subfr, order);
    if st.use_interpolated_nlsfs && !st.first_frame_after_reset && st.nb_subfr == MAX_NB_SUBFR {
        // optimal solution for the last 10 ms
        let mut a_tmp_q16 = [0i32; MAX_LPC_ORDER];
        let (res_tmp_nrg, res_tmp_nrg_q) =
            burg_modified(&mut a_tmp_q16, &x[2 * subfr_length..], min_inv_gain_q30, subfr_length, 2, order);
        // subtract its residual energy, which is easier than adding it in every iteration below
        let shift = res_tmp_nrg_q - res_nrg_q;
        if shift >= 0 {
            if shift < 32 {
                res_nrg = res_nrg.wrapping_sub(res_tmp_nrg >> shift);
            }
        } else {
            res_nrg = (res_nrg >> -shift).wrapping_sub(res_tmp_nrg);
            res_nrg_q = res_tmp_nrg_q;
        }
        a2nlsf(nlsf_q15, &mut a_tmp_q16, order);
        let mut nlsf0_q15 = [0i16; MAX_LPC_ORDER];
        let mut a_tmp_q12 = [0i16; MAX_LPC_ORDER];
        let mut lpc_res = [0i16; 2 * (80 + MAX_LPC_ORDER)];
        for k in (0..=3).rev() {
            interpolate(&mut nlsf0_q15, &st.prev_nlsfq_q15, nlsf_q15, k, order);
            nlsf2a(&mut a_tmp_q12, &nlsf0_q15, order);
            lpc_analysis_filter(&mut lpc_res, x, &a_tmp_q12, 2 * subfr_length, order);
            let (mut res_nrg0, rshift0) = sum_sqr_shift(&lpc_res[order..subfr_length]);
            let (mut res_nrg1, rshift1) = sum_sqr_shift(&lpc_res[order + subfr_length..2 * subfr_length]);
            let shift = rshift0 - rshift1;
            let res_nrg_interp_q = if shift >= 0 {
                res_nrg1 >>= shift;
                -rshift0
            } else {
                res_nrg0 >>= -shift;
                -rshift1
            };
            let res_nrg_interp = res_nrg0.wrapping_add(res_nrg1);
            let shift = res_nrg_interp_q - res_nrg_q;
            let is_interp_lower = if shift >= 0 {
                (res_nrg_interp >> shift) < res_nrg
            } else if -shift < 32 {
                res_nrg_interp < (res_nrg >> -shift)
            } else {
                false
            };
            if is_interp_lower {
                res_nrg = res_nrg_interp;
                res_nrg_q = res_nrg_interp_q;
                st.indices.nlsf_interp_coef_q2 = k as i8;
            }
        }
    }
    if st.indices.nlsf_interp_coef_q2 == 4 {
        a2nlsf(nlsf_q15, &mut a_q16, order);
    }
}

/// The `rshifts > -2` update step of `burg_modified` with NEON, four `k` per vector: lane `j` of
/// a block holds element `k = 4 * block + j`. The scalar code adds the subframes one after the
/// other into the same elements and sums `tmp1` / `tmp2` over `k`; here each product is computed
/// as there (`silk_SMLAWB` is `SQDMULH` against the sample shifted left by 15) and the wrapping
/// sums are taken in another order, which gives the same values. Each subframe is copied between
/// zeros, so the samples past either end read as 0 and the lanes past `n` add nothing.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{QA, SILK_MAX_ORDER_LPC};
    use crate::silk::define::{MAX_LPC_ORDER, MAX_NB_SUBFR, MAX_SUB_FRAME_LENGTH};
    use std::arch::aarch64::*;

    /// Zeros on each side of a subframe, at least the 4 samples a block reads past an end.
    const PAD: usize = 4;
    /// Room for the longest subframe of `find_lpc` (80 + 16 samples).
    const STRIDE: usize = MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER + 2 * PAD;

    pub(super) struct Padded {
        buf: [[i16; STRIDE]; MAX_NB_SUBFR],
        subfr_length: usize,
        nb_subfr: usize,
    }

    impl Padded {
        /// `None` for shapes `find_lpc` does not use (the scalar step takes them).
        pub(super) fn new(x: &[i16], subfr_length: usize, nb_subfr: usize) -> Option<Self> {
            if nb_subfr > MAX_NB_SUBFR || subfr_length + 2 * PAD > STRIDE {
                return None;
            }
            let mut buf = [[0i16; STRIDE]; MAX_NB_SUBFR];
            for (s, b) in buf.iter_mut().enumerate().take(nb_subfr) {
                b[PAD..PAD + subfr_length].copy_from_slice(&x[s * subfr_length..(s + 1) * subfr_length]);
            }
            Some(Padded { buf, subfr_length, nb_subfr })
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        pub(super) fn step(
            &self,
            c_first_row: &mut [i32; SILK_MAX_ORDER_LPC],
            c_last_row: &mut [i32; SILK_MAX_ORDER_LPC],
            caf: &mut [i32; SILK_MAX_ORDER_LPC + 1],
            cab: &mut [i32; SILK_MAX_ORDER_LPC + 1],
            af_qa: &[i32; SILK_MAX_ORDER_LPC],
            n: usize,
            rshifts: i32,
        ) {
            let len = self.subfr_length;
            assert!(n < len && n < SILK_MAX_ORDER_LPC);
            // blocks covering k < n (rows) and k <= n (caf, cab)
            let rows = n.div_ceil(4);
            let cols = (n + 1).div_ceil(4);
            assert!(4 * cols <= SILK_MAX_ORDER_LPC);
            // SAFETY: NEON is baseline on aarch64. Sample reads stay within `buf[s]`: a block
            // starts at least at `PAD + n + 1 - 4 * cols >= PAD - 3` and ends at most at
            // `PAD + len - n - 1 + 4 * cols - 1 <= PAD + len + 2 < STRIDE`; the arrays hold at
            // least `4 * cols` elements (asserted).
            unsafe {
                let mut cf = [vdupq_n_s32(0); SILK_MAX_ORDER_LPC / 4];
                let mut cl = cf;
                let mut f = cf;
                let mut b = cf;
                let afv: [int32x4_t; SILK_MAX_ORDER_LPC / 4] =
                    std::array::from_fn(|j| vld1q_s32(af_qa.as_ptr().add(4 * j)));
                // samples << 15, the SQDMULH operand of `silk_SMLAWB`
                let down = |p: *const i16| vshll_n_s16::<15>(vrev64_s16(vld1_s16(p)));
                let up = |p: *const i16| vshll_n_s16::<15>(vld1_s16(p));
                if rshifts <= -2 {
                    self.step_low(&mut cf, &mut cl, &mut f, &mut b, &afv, n, rows, cols, rshifts);
                }
                for s in 0..self.nb_subfr * (rshifts > -2) as usize {
                    let xp = self.buf[s].as_ptr().add(PAD);
                    let xn = *xp.add(n) as i32;
                    let xe = *xp.add(len - n - 1) as i32;
                    let x1 = xn.wrapping_shl((16 - rshifts) as u32).wrapping_neg();
                    let x2 = xe.wrapping_shl((16 - rshifts) as u32).wrapping_neg();
                    let mut t1 = vdupq_n_s32(0);
                    let mut t2 = vdupq_n_s32(0);
                    for j in 0..rows {
                        // k = 4j..4j+4: xp[n - k - 1] (read down), xp[len - n + k] (read up)
                        let h = down(xp.add(n).wrapping_sub(4 * j + 4));
                        let t = up(xp.add(len - n + 4 * j));
                        cf[j] = vaddq_s32(cf[j], vqdmulhq_n_s32(h, x1));
                        cl[j] = vaddq_s32(cl[j], vqdmulhq_n_s32(t, x2));
                        t1 = vaddq_s32(t1, vqdmulhq_s32(afv[j], h));
                        t2 = vaddq_s32(t2, vqdmulhq_s32(afv[j], t));
                    }
                    let tmp1 = (xn << (QA - 16)).wrapping_add(vaddvq_s32(t1));
                    let tmp2 = (xe << (QA - 16)).wrapping_add(vaddvq_s32(t2));
                    let tmp1 = tmp1.wrapping_neg().wrapping_shl((32 - QA - rshifts) as u32);
                    let tmp2 = tmp2.wrapping_neg().wrapping_shl((32 - QA - rshifts) as u32);
                    for j in 0..cols {
                        // k = 4j..4j+4: xp[n - k] (down), xp[len - n + k - 1] (up)
                        let h = down(xp.add(n + 1).wrapping_sub(4 * j + 4));
                        let t = up(xp.add(len - n - 1 + 4 * j));
                        f[j] = vaddq_s32(f[j], vqdmulhq_n_s32(h, tmp1));
                        b[j] = vaddq_s32(b[j], vqdmulhq_n_s32(t, tmp2));
                    }
                }
                for j in 0..rows {
                    let p = c_first_row.as_mut_ptr().add(4 * j);
                    vst1q_s32(p, vaddq_s32(vld1q_s32(p), cf[j]));
                    let p = c_last_row.as_mut_ptr().add(4 * j);
                    vst1q_s32(p, vaddq_s32(vld1q_s32(p), cl[j]));
                }
                for j in 0..cols {
                    let p = caf.as_mut_ptr().add(4 * j);
                    vst1q_s32(p, vaddq_s32(vld1q_s32(p), f[j]));
                    let p = cab.as_mut_ptr().add(4 * j);
                    vst1q_s32(p, vaddq_s32(vld1q_s32(p), b[j]));
                }
            }
        }

        /// The `rshifts <= -2` step (low-level signals): 32-bit products instead of
        /// `silk_SMLAWB`, the coefficients rounded to Q17, and `silk_SMLAWW` for C*Af and C*Ab.
        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        unsafe fn step_low(
            &self,
            cf: &mut [int32x4_t; SILK_MAX_ORDER_LPC / 4],
            cl: &mut [int32x4_t; SILK_MAX_ORDER_LPC / 4],
            f: &mut [int32x4_t; SILK_MAX_ORDER_LPC / 4],
            b: &mut [int32x4_t; SILK_MAX_ORDER_LPC / 4],
            afv: &[int32x4_t; SILK_MAX_ORDER_LPC / 4],
            n: usize,
            rows: usize,
            cols: usize,
            rshifts: i32,
        ) {
            let len = self.subfr_length;
            // SAFETY: as in `step`.
            unsafe {
                let down = |p: *const i16| vmovl_s16(vrev64_s16(vld1_s16(p)));
                let up = |p: *const i16| vmovl_s16(vld1_s16(p));
                // `silk_RSHIFT_ROUND(Af_QA[k], QA - 17)`
                let atmp: [int32x4_t; SILK_MAX_ORDER_LPC / 4] = std::array::from_fn(|j| vrshrq_n_s32::<{ QA - 17 }>(afv[j]));
                let sh = vdupq_n_s32(-rshifts - 1);
                // `silk_SMLAWW(a, b, c)`: a + (b * c) >> 16 with a 64-bit product
                let smulww = |b: i32, c: int32x4_t| {
                    let lo = vmull_n_s32(vget_low_s32(c), b);
                    let hi = vmull_high_n_s32(c, b);
                    vcombine_s32(vshrn_n_s64::<16>(lo), vshrn_n_s64::<16>(hi))
                };
                for s in 0..self.nb_subfr {
                    let xp = self.buf[s].as_ptr().add(PAD);
                    let xn = *xp.add(n) as i32;
                    let xe = *xp.add(len - n - 1) as i32;
                    let x1 = xn.wrapping_shl((-rshifts) as u32).wrapping_neg();
                    let x2 = xe.wrapping_shl((-rshifts) as u32).wrapping_neg();
                    let mut t1 = vdupq_n_s32(0);
                    let mut t2 = vdupq_n_s32(0);
                    for j in 0..rows {
                        let h = down(xp.add(n).wrapping_sub(4 * j + 4));
                        let t = up(xp.add(len - n + 4 * j));
                        cf[j] = vmlaq_n_s32(cf[j], h, x1);
                        cl[j] = vmlaq_n_s32(cl[j], t, x2);
                        t1 = vmlaq_s32(t1, h, atmp[j]);
                        t2 = vmlaq_s32(t2, t, atmp[j]);
                    }
                    let tmp1 = xn.wrapping_shl(17).wrapping_add(vaddvq_s32(t1)).wrapping_neg();
                    let tmp2 = xe.wrapping_shl(17).wrapping_add(vaddvq_s32(t2)).wrapping_neg();
                    for j in 0..cols {
                        let h = vshlq_s32(down(xp.add(n + 1).wrapping_sub(4 * j + 4)), sh);
                        let t = vshlq_s32(up(xp.add(len - n - 1 + 4 * j)), sh);
                        f[j] = vaddq_s32(f[j], smulww(tmp1, h));
                        b[j] = vaddq_s32(b[j], smulww(tmp2, t));
                    }
                }
            }
        }
    }
}
