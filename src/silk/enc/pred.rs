//! Short-term prediction: `float/burg_modified_FLP.c`, `float/find_LPC_FLP.c`,
//! `A2NLSF.c`, `interpolate.c` and the float wrappers around them.

use super::flp;
use super::state::{EncCtrl, EncState};
use crate::silk::define::{MAX_LPC_ORDER, MAX_NB_SUBFR};
use crate::silk::fixed::{rshift_round, smlaww};
use crate::silk::nlsf::{bwexpander_32, nlsf2a};
use crate::silk::tables::LSF_COS_TAB_Q12;

const FIND_LPC_COND_FAC: f32 = 1e-5;

/// `silk_burg_modified_FLP`: LPC coefficients `a` (order `d`) of `nb_subfr`
/// segments of `subfr_length`; returns the residual energy.
pub(crate) fn burg_modified(
    a: &mut [f32],
    x: &[f32],
    min_inv_gain: f32,
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::arch::stock_x86::fast() && crate::arch::cpu::avx2_fma() && d <= 24 && subfr_length <= MAX_BURG_L {
        // SAFETY: AVX2 and FMA detected.
        return unsafe { burg_modified_fast(a, x, min_inv_gain, subfr_length, nb_subfr, d) };
    }
    if crate::arch::stock_x86::silk_fused() {
        return burg_modified_arm(a, x, min_inv_gain, subfr_length, nb_subfr, d);
    }
    let mut c0 = flp::energy(x, nb_subfr * subfr_length);
    let mut c_first = [0f64; 24];
    for s in 0..nb_subfr {
        let xp = &x[s * subfr_length..];
        for n in 1..=d {
            c_first[n - 1] += flp::inner_product(xp, &xp[n..], subfr_length - n);
        }
    }
    let mut c_last = c_first;
    let mut caf = [0f64; 25];
    let mut cab = [0f64; 25];
    let mut af = [0f64; 24];
    let init = c0 + FIND_LPC_COND_FAC as f64 * c0 + 1e-9f32 as f64;
    caf[0] = init;
    cab[0] = init;
    let mut inv_gain = 1.0f64;
    let mut reached_max_gain = false;
    let min_inv = min_inv_gain as f64;
    for n in 0..d {
        for s in 0..nb_subfr {
            let xp = &x[s * subfr_length..];
            let l = subfr_length;
            let mut tmp1 = xp[n] as f64;
            let mut tmp2 = xp[l - n - 1] as f64;
            for k in 0..n {
                // products of two floats are formed in float
                c_first[k] -= (xp[n] * xp[n - k - 1]) as f64;
                c_last[k] -= (xp[l - n - 1] * xp[l - n + k]) as f64;
                let at = af[k];
                tmp1 += xp[n - k - 1] as f64 * at;
                tmp2 += xp[l - n + k] as f64 * at;
            }
            for k in 0..=n {
                caf[k] -= tmp1 * xp[n - k] as f64;
                cab[k] -= tmp2 * xp[l - n + k - 1] as f64;
            }
        }
        let mut tmp1 = c_first[n];
        let mut tmp2 = c_last[n];
        for k in 0..n {
            let at = af[k];
            tmp1 += c_last[n - k - 1] * at;
            tmp2 += c_first[n - k - 1] * at;
        }
        caf[n + 1] = tmp1;
        cab[n + 1] = tmp2;
        let mut num = cab[n + 1];
        let mut nrg_b = cab[0];
        let mut nrg_f = caf[0];
        for k in 0..n {
            let at = af[k];
            num += cab[n - k] * at;
            nrg_b += cab[k + 1] * at;
            nrg_f += caf[k + 1] * at;
        }
        let mut rc = -2.0 * num / (nrg_f + nrg_b);
        let t = inv_gain * (1.0 - rc * rc);
        if t <= min_inv {
            rc = (1.0 - min_inv / inv_gain).sqrt();
            if num > 0.0 {
                rc = -rc;
            }
            inv_gain = min_inv;
            reached_max_gain = true;
        } else {
            inv_gain = t;
        }
        for k in 0..(n + 1) >> 1 {
            let t1 = af[k];
            let t2 = af[n - k - 1];
            af[k] = t1 + rc * t2;
            af[n - k - 1] = t2 + rc * t1;
        }
        af[n] = rc;
        if reached_max_gain {
            for v in &mut af[n + 1..d] {
                *v = 0.0;
            }
            break;
        }
        for k in 0..=n + 1 {
            let t1 = caf[k];
            caf[k] += rc * cab[n + 1 - k];
            cab[n + 1 - k] += rc * t1;
        }
    }
    let nrg_f = if reached_max_gain {
        for k in 0..d {
            a[k] = (-af[k]) as f32;
        }
        for s in 0..nb_subfr {
            c0 -= flp::energy(&x[s * subfr_length..], d);
        }
        c0 * inv_gain
    } else {
        let mut nf = caf[0];
        let mut t1 = 1.0f64;
        for k in 0..d {
            let at = af[k];
            nf += caf[k + 1] * at;
            t1 += at * at;
            a[k] = (-at) as f32;
        }
        nf -= FIND_LPC_COND_FAC as f64 * c0 * t1;
        nf
    };
    nrg_f as f32
}

/// `silk_burg_modified_FLP` as clang builds it for arm64 (stock arm64 mode). Double products
/// fused onto their sums, except where clang vectorizes a reduction: the `tmp1`/`tmp2` sums of the
/// update loop and the final `nrg_f`/`tmp1` loop run 8 at a time unfused when there are at least
/// 8 terms, the remainder fused. Float products widened before a double add (`C_first_row -=
/// x*x`) cannot be fused and are not.
fn burg_modified_arm(
    a: &mut [f32],
    x: &[f32],
    min_inv_gain: f32,
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
) -> f32 {
    let split = |n: usize| if n >= 8 { n & !7 } else { 0 };
    let mut c0 = flp::energy(x, nb_subfr * subfr_length);
    let mut c_first = [0f64; 24];
    for s in 0..nb_subfr {
        let xp = &x[s * subfr_length..];
        for n in 1..=d {
            c_first[n - 1] += flp::inner_product(xp, &xp[n..], subfr_length - n);
        }
    }
    let mut c_last = c_first;
    let mut caf = [0f64; 25];
    let mut cab = [0f64; 25];
    let mut af = [0f64; 24];
    let init = (FIND_LPC_COND_FAC as f64).mul_add(c0, c0) + 1e-9f32 as f64;
    caf[0] = init;
    cab[0] = init;
    let mut inv_gain = 1.0f64;
    let mut reached_max_gain = false;
    let min_inv = min_inv_gain as f64;
    for n in 0..d {
        let fused_from = split(n);
        for s in 0..nb_subfr {
            let xp = &x[s * subfr_length..];
            let l = subfr_length;
            let mut tmp1 = xp[n] as f64;
            let mut tmp2 = xp[l - n - 1] as f64;
            for k in 0..n {
                c_first[k] -= (xp[n] * xp[n - k - 1]) as f64;
                c_last[k] -= (xp[l - n - 1] * xp[l - n + k]) as f64;
                let at = af[k];
                let (p, q) = (xp[n - k - 1] as f64, xp[l - n + k] as f64);
                if k < fused_from {
                    tmp1 += p * at;
                    tmp2 += q * at;
                } else {
                    tmp1 = p.mul_add(at, tmp1);
                    tmp2 = q.mul_add(at, tmp2);
                }
            }
            for k in 0..=n {
                caf[k] = (-tmp1).mul_add(xp[n - k] as f64, caf[k]);
                cab[k] = (-tmp2).mul_add(xp[l - n + k - 1] as f64, cab[k]);
            }
        }
        let mut tmp1 = c_first[n];
        let mut tmp2 = c_last[n];
        for k in 0..n {
            let at = af[k];
            tmp1 = c_last[n - k - 1].mul_add(at, tmp1);
            tmp2 = c_first[n - k - 1].mul_add(at, tmp2);
        }
        caf[n + 1] = tmp1;
        cab[n + 1] = tmp2;
        let mut num = cab[n + 1];
        let mut nrg_b = cab[0];
        let mut nrg_f = caf[0];
        for k in 0..n {
            let at = af[k];
            num = cab[n - k].mul_add(at, num);
            nrg_b = cab[k + 1].mul_add(at, nrg_b);
            nrg_f = caf[k + 1].mul_add(at, nrg_f);
        }
        let mut rc = -2.0 * num / (nrg_f + nrg_b);
        let t = inv_gain * (-rc).mul_add(rc, 1.0);
        if t <= min_inv {
            rc = (1.0 - min_inv / inv_gain).sqrt();
            if num > 0.0 {
                rc = -rc;
            }
            inv_gain = min_inv;
            reached_max_gain = true;
        } else {
            inv_gain = t;
        }
        for k in 0..(n + 1) >> 1 {
            let t1 = af[k];
            let t2 = af[n - k - 1];
            af[k] = rc.mul_add(t2, t1);
            af[n - k - 1] = rc.mul_add(t1, t2);
        }
        af[n] = rc;
        if reached_max_gain {
            for v in &mut af[n + 1..d] {
                *v = 0.0;
            }
            break;
        }
        for k in 0..=n + 1 {
            let t1 = caf[k];
            caf[k] = rc.mul_add(cab[n + 1 - k], caf[k]);
            cab[n + 1 - k] = rc.mul_add(t1, cab[n + 1 - k]);
        }
    }
    let nrg_f = if reached_max_gain {
        for k in 0..d {
            a[k] = (-af[k]) as f32;
        }
        for s in 0..nb_subfr {
            c0 -= flp::energy(&x[s * subfr_length..], d);
        }
        c0 * inv_gain
    } else {
        let fused_from = split(d);
        let mut nf = caf[0];
        let mut t1 = 1.0f64;
        for k in 0..d {
            let at = af[k];
            if k < fused_from {
                nf += caf[k + 1] * at;
                t1 += at * at;
            } else {
                nf = caf[k + 1].mul_add(at, nf);
                t1 = at.mul_add(at, t1);
            }
            a[k] = (-at) as f32;
        }
        (-(FIND_LPC_COND_FAC as f64 * c0)).mul_add(t1, nf)
    };
    nrg_f as f32
}

#[cfg(target_arch = "x86_64")]
const MAX_BURG_L: usize = 128;

/// Sum of `a[i] * b[i]` in four interleaved FMA accumulators (fast mode).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot4(a: &[f32], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = [0f64; 4];
    let mut i = 0;
    while i + 4 <= n {
        for l in 0..4 {
            acc[l] = (a[i + l] as f64).mul_add(b[i + l], acc[l]);
        }
        i += 4;
    }
    let mut r = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    while i < n {
        r = (a[i] as f64).mul_add(b[i], r);
        i += 1;
    }
    r
}

/// Fast mode [`burg_modified`]: each segment is also kept reversed, so every inner loop runs
/// forward over contiguous data; the sums are reassociated into lanes and use FMA. Not bit-exact.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn burg_modified_fast(
    a: &mut [f32],
    x: &[f32],
    min_inv_gain: f32,
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
) -> f32 {
    let l = subfr_length;
    let mut rev = [[0f32; MAX_BURG_L]; MAX_NB_SUBFR];
    for s in 0..nb_subfr {
        for i in 0..l {
            rev[s][l - 1 - i] = x[s * l + i];
        }
    }
    let mut c0 = flp::energy(x, nb_subfr * l);
    let mut c_first = [0f64; 24];
    for s in 0..nb_subfr {
        let xp = &x[s * l..];
        for n in 1..=d {
            c_first[n - 1] += flp::inner_product(xp, &xp[n..], l - n);
        }
    }
    let mut c_last = c_first;
    let mut caf = [0f64; 25];
    let mut cab = [0f64; 25];
    let mut af = [0f64; 24];
    let init = c0 + FIND_LPC_COND_FAC as f64 * c0 + 1e-9f32 as f64;
    caf[0] = init;
    cab[0] = init;
    let mut inv_gain = 1.0f64;
    let mut reached_max_gain = false;
    let min_inv = min_inv_gain as f64;
    for n in 0..d {
        for s in 0..nb_subfr {
            let (f, r) = (&x[s * l..s * l + l], &rev[s][..l]);
            // xp[n - k - 1] = r[l - n + k], xp[l - n + k] = f[l - n + k], xp[n - k] = r[l - 1 - n + k]
            let (xn, xe) = (f[n] as f64, f[l - n - 1] as f64);
            let rb = &r[l - n..l];
            let fb = &f[l - n..l];
            for k in 0..n {
                c_first[k] = (-xn).mul_add(rb[k] as f64, c_first[k]);
                c_last[k] = (-xe).mul_add(fb[k] as f64, c_last[k]);
            }
            let tmp1 = xn + dot4(rb, &af[..n]);
            let tmp2 = xe + dot4(fb, &af[..n]);
            let rc_ = &r[l - 1 - n..l];
            let fc = &f[l - n - 1..l];
            for k in 0..=n {
                caf[k] = (-tmp1).mul_add(rc_[k] as f64, caf[k]);
                cab[k] = (-tmp2).mul_add(fc[k] as f64, cab[k]);
            }
        }
        let mut tmp1 = c_first[n];
        let mut tmp2 = c_last[n];
        for k in 0..n {
            let at = af[k];
            tmp1 = c_last[n - k - 1].mul_add(at, tmp1);
            tmp2 = c_first[n - k - 1].mul_add(at, tmp2);
        }
        caf[n + 1] = tmp1;
        cab[n + 1] = tmp2;
        let mut num = cab[n + 1];
        let mut nrg_b = cab[0];
        let mut nrg_f = caf[0];
        for k in 0..n {
            let at = af[k];
            num = cab[n - k].mul_add(at, num);
            nrg_b = cab[k + 1].mul_add(at, nrg_b);
            nrg_f = caf[k + 1].mul_add(at, nrg_f);
        }
        let mut rc = -2.0 * num / (nrg_f + nrg_b);
        let t = inv_gain * (1.0 - rc * rc);
        if t <= min_inv {
            rc = (1.0 - min_inv / inv_gain).sqrt();
            if num > 0.0 {
                rc = -rc;
            }
            inv_gain = min_inv;
            reached_max_gain = true;
        } else {
            inv_gain = t;
        }
        for k in 0..(n + 1) >> 1 {
            let t1 = af[k];
            let t2 = af[n - k - 1];
            af[k] = rc.mul_add(t2, t1);
            af[n - k - 1] = rc.mul_add(t1, t2);
        }
        af[n] = rc;
        if reached_max_gain {
            for v in &mut af[n + 1..d] {
                *v = 0.0;
            }
            break;
        }
        for k in 0..=n + 1 {
            let t1 = caf[k];
            caf[k] = rc.mul_add(cab[n + 1 - k], caf[k]);
            cab[n + 1 - k] = rc.mul_add(t1, cab[n + 1 - k]);
        }
    }
    let nrg_f = if reached_max_gain {
        for k in 0..d {
            a[k] = (-af[k]) as f32;
        }
        for s in 0..nb_subfr {
            c0 -= flp::energy(&x[s * l..], d);
        }
        c0 * inv_gain
    } else {
        let mut nf = caf[0];
        let mut t1 = 1.0f64;
        for k in 0..d {
            let at = af[k];
            nf = caf[k + 1].mul_add(at, nf);
            t1 = at.mul_add(at, t1);
            a[k] = (-at) as f32;
        }
        nf -= FIND_LPC_COND_FAC as f64 * c0 * t1;
        nf
    };
    nrg_f as f32
}

/// `silk_A2NLSF_trans_poly`.
fn a2nlsf_trans_poly(p: &mut [i32], dd: usize) {
    for k in 2..=dd {
        for n in (k + 1..=dd).rev() {
            p[n - 2] = p[n - 2].wrapping_sub(p[n]);
        }
        p[k - 2] = p[k - 2].wrapping_sub(p[k] << 1);
    }
}

/// `silk_A2NLSF_eval_poly`.
fn a2nlsf_eval_poly(p: &[i32], x: i32, dd: usize) -> i32 {
    let mut y = p[dd];
    let x_q16 = x << 4;
    for n in (0..dd).rev() {
        y = smlaww(p[n], y, x_q16);
    }
    y
}

/// `silk_A2NLSF_init`.
fn a2nlsf_init(a_q16: &[i32], p: &mut [i32], q: &mut [i32], dd: usize) {
    p[dd] = 1 << 16;
    q[dd] = 1 << 16;
    for k in 0..dd {
        p[k] = (-a_q16[dd - k - 1]).wrapping_sub(a_q16[dd + k]);
        q[k] = (-a_q16[dd - k - 1]).wrapping_add(a_q16[dd + k]);
    }
    for k in (1..=dd).rev() {
        p[k - 1] = p[k - 1].wrapping_sub(p[k]);
        q[k - 1] = q[k - 1].wrapping_add(q[k]);
    }
    a2nlsf_trans_poly(p, dd);
    a2nlsf_trans_poly(q, dd);
}

/// `silk_A2NLSF`: LPC (Q16) to NLSF (Q15); `a_q16` may be bandwidth-expanded.
pub(crate) fn a2nlsf(nlsf: &mut [i16], a_q16: &mut [i32], d: usize) {
    const BIN_DIV_STEPS: i32 = 3;
    const MAX_ITERATIONS: i32 = 16;
    const TAB_SZ: usize = 128;
    let dd = d >> 1;
    let mut pq = [[0i32; 9]; 2];
    {
        let (p, q) = pq.split_at_mut(1);
        a2nlsf_init(a_q16, &mut p[0], &mut q[0], dd);
    }
    let mut which = 0usize;
    let mut xlo = LSF_COS_TAB_Q12[0] as i32;
    let mut ylo = a2nlsf_eval_poly(&pq[which], xlo, dd);
    let mut root_ix;
    if ylo < 0 {
        nlsf[0] = 0;
        which = 1;
        ylo = a2nlsf_eval_poly(&pq[which], xlo, dd);
        root_ix = 1;
    } else {
        root_ix = 0;
    }
    let mut k = 1usize;
    let mut i = 0;
    let mut thr = 0;
    loop {
        let mut xhi = LSF_COS_TAB_Q12[k] as i32;
        let mut yhi = a2nlsf_eval_poly(&pq[which], xhi, dd);
        if (ylo <= 0 && yhi >= thr) || (ylo >= 0 && yhi <= -thr) {
            thr = if yhi == 0 { 1 } else { 0 };
            let mut ffrac = -256i32;
            for m in 0..BIN_DIV_STEPS {
                let xmid = rshift_round(xlo + xhi, 1);
                let ymid = a2nlsf_eval_poly(&pq[which], xmid, dd);
                if (ylo <= 0 && ymid >= 0) || (ylo >= 0 && ymid <= 0) {
                    xhi = xmid;
                    yhi = ymid;
                } else {
                    xlo = xmid;
                    ylo = ymid;
                    ffrac += 128 >> m;
                }
            }
            if ylo.abs() < 65536 {
                let den = ylo - yhi;
                let nom = (ylo << (8 - BIN_DIV_STEPS)) + (den >> 1);
                if den != 0 {
                    ffrac += nom / den;
                }
            } else {
                ffrac += ylo / ((ylo - yhi) >> (8 - BIN_DIV_STEPS));
            }
            nlsf[root_ix] = (((k as i32) << 8) + ffrac).min(i16::MAX as i32) as i16;
            root_ix += 1;
            if root_ix >= d {
                break;
            }
            which = root_ix & 1;
            xlo = LSF_COS_TAB_Q12[k - 1] as i32;
            ylo = (1 - (root_ix as i32 & 2)) << 12;
        } else {
            k += 1;
            xlo = xhi;
            ylo = yhi;
            thr = 0;
            if k > TAB_SZ {
                i += 1;
                if i > MAX_ITERATIONS {
                    nlsf[0] = ((1 << 15) / (d as i32 + 1)) as i16;
                    for k in 1..d {
                        nlsf[k] = nlsf[k - 1].wrapping_add(nlsf[0]);
                    }
                    return;
                }
                bwexpander_32(a_q16, d, 65536 - (1 << i));
                {
                    let (p, q) = pq.split_at_mut(1);
                    a2nlsf_init(a_q16, &mut p[0], &mut q[0], dd);
                }
                which = 0;
                xlo = LSF_COS_TAB_Q12[0] as i32;
                ylo = a2nlsf_eval_poly(&pq[which], xlo, dd);
                if ylo < 0 {
                    nlsf[0] = 0;
                    which = 1;
                    ylo = a2nlsf_eval_poly(&pq[which], xlo, dd);
                    root_ix = 1;
                } else {
                    root_ix = 0;
                }
                k = 1;
            }
        }
    }
}

/// `silk_A2NLSF_FLP`.
pub(crate) fn a2nlsf_flp(nlsf: &mut [i16], ar: &[f32], order: usize) {
    let mut a = [0i32; MAX_LPC_ORDER];
    for i in 0..order {
        a[i] = flp::float2int(ar[i] * 65536.0f32);
    }
    a2nlsf(nlsf, &mut a, order);
}

/// `silk_NLSF2A_FLP`.
pub(crate) fn nlsf2a_flp(ar: &mut [f32], nlsf: &[i16], order: usize) {
    let mut a = [0i16; MAX_LPC_ORDER];
    nlsf2a(&mut a, nlsf, order);
    for i in 0..order {
        ar[i] = a[i] as f32 * (1.0f32 / 4096.0);
    }
}

/// `silk_interpolate`.
pub(crate) fn interpolate(out: &mut [i16], x0: &[i16], x1: &[i16], ifact_q2: i32, d: usize) {
    for i in 0..d {
        out[i] = (x0[i] as i32 + (((x1[i] as i32 - x0[i] as i32) * ifact_q2) >> 2)) as i16;
    }
}

/// `silk_find_LPC_FLP`: NLSFs of the frame (and the interpolation factor in
/// `st.indices.nlsf_interp_coef_q2`). `x` is the gain-normalised
/// `nb_subfr * (subfr_length + order)` signal.
pub(crate) fn find_lpc(st: &mut EncState, nlsf_q15: &mut [i16], x: &[f32], min_inv_gain: f32) {
    let order = st.predict_lpc_order;
    let subfr_length = st.subfr_length + order;
    let mut a = [0f32; MAX_LPC_ORDER];
    st.indices.nlsf_interp_coef_q2 = 4;
    let mut res_nrg = burg_modified(&mut a, x, min_inv_gain, subfr_length, st.nb_subfr, order);
    if st.use_interpolated_nlsfs && !st.first_frame_after_reset && st.nb_subfr == MAX_NB_SUBFR {
        let mut a_tmp = [0f32; MAX_LPC_ORDER];
        res_nrg -= burg_modified(
            &mut a_tmp,
            &x[(MAX_NB_SUBFR / 2) * subfr_length..],
            min_inv_gain,
            subfr_length,
            MAX_NB_SUBFR / 2,
            order,
        );
        a2nlsf_flp(nlsf_q15, &a_tmp, order);
        let mut res_nrg_2nd = f32::MAX;
        let mut nlsf0 = [0i16; MAX_LPC_ORDER];
        let mut lpc_res = [0f32; 320 + MAX_NB_SUBFR * MAX_LPC_ORDER];
        for k in (0..=3).rev() {
            interpolate(&mut nlsf0, &st.prev_nlsfq_q15, nlsf_q15, k, order);
            nlsf2a_flp(&mut a_tmp, &nlsf0, order);
            flp::lpc_analysis_filter(&mut lpc_res, &a_tmp, x, 2 * subfr_length, order);
            let res_nrg_interp = (flp::energy(&lpc_res[order..], subfr_length - order)
                + flp::energy(&lpc_res[order + subfr_length..], subfr_length - order))
                as f32;
            if res_nrg_interp < res_nrg {
                res_nrg = res_nrg_interp;
                st.indices.nlsf_interp_coef_q2 = k as i8;
            } else if res_nrg_interp > res_nrg_2nd {
                break;
            }
            res_nrg_2nd = res_nrg_interp;
        }
    }
    if st.indices.nlsf_interp_coef_q2 == 4 {
        a2nlsf_flp(nlsf_q15, &a, order);
    }
}

/// `silk_residual_energy_FLP`: per-subframe energy of the LPC residual of the
/// gain-normalised `x` (blocks of `subfr_length + order`), times gain².
pub(crate) fn residual_energy(
    nrgs: &mut [f32],
    x: &[f32],
    a: &[[f32; MAX_LPC_ORDER]; 2],
    gains: &[f32],
    subfr_length: usize,
    nb_subfr: usize,
    order: usize,
) {
    let mut res = [0f32; (320 + MAX_NB_SUBFR * MAX_LPC_ORDER) / 2];
    let shift = order + subfr_length;
    for half in 0..nb_subfr / 2 {
        flp::lpc_analysis_filter(&mut res, &a[half], &x[2 * half * shift..], 2 * shift, order);
        for s in 0..2 {
            let g = gains[2 * half + s];
            nrgs[2 * half + s] = ((g * g) as f64 * flp::energy(&res[order + s * shift..], subfr_length)) as f32;
        }
    }
}

/// `silk_find_pred_coefs_FLP`: LTP (voiced) and LPC analysis/quantisation.
/// `res_pitch[rp_off..]` and `x[x_off..]` start at the current frame, with
/// history before them.
pub(crate) fn find_pred_coefs(
    st: &mut EncState,
    ctrl: &mut EncCtrl,
    res_pitch: &[f32],
    rp_off: usize,
    x: &[f32],
    x_off: usize,
    cond_coding: i32,
) {
    use super::ltp::{self, LTP_ORDER};
    let nb = st.nb_subfr;
    let sub = st.subfr_length;
    let order = st.predict_lpc_order;
    let mut inv_gains = [0f32; MAX_NB_SUBFR];
    for i in 0..nb {
        inv_gains[i] = 1.0f32 / ctrl.gains[i];
    }
    let mut lpc_in_pre = [0f32; MAX_NB_SUBFR * MAX_LPC_ORDER + 320];
    if st.indices.signal_type == 2 {
        let mut xx = [0f32; MAX_NB_SUBFR * LTP_ORDER * LTP_ORDER];
        let mut x_x = [0f32; MAX_NB_SUBFR * LTP_ORDER];
        ltp::find_ltp(&mut xx, &mut x_x, res_pitch, rp_off, &ctrl.pitch_l, sub, nb);
        ctrl.ltp_red_cod_gain = ltp::quant_ltp_gains(
            &mut ctrl.ltp_coef,
            &mut st.indices.ltp_index,
            &mut st.indices.per_index,
            &mut st.sum_log_gain_q7,
            &xx,
            &x_x,
            sub,
            nb,
        );
        ltp::ltp_scale_ctrl(st, ctrl, cond_coding);
        ltp::ltp_analysis_filter(
            &mut lpc_in_pre,
            x,
            x_off - order,
            &ctrl.ltp_coef,
            &ctrl.pitch_l,
            &inv_gains,
            sub,
            nb,
            order,
        );
    } else {
        let mut xp = x_off - order;
        let mut op = 0;
        for &g in &inv_gains[..nb] {
            for i in 0..sub + order {
                lpc_in_pre[op + i] = g * x[xp + i];
            }
            op += sub + order;
            xp += sub;
        }
        ctrl.ltp_coef[..nb * LTP_ORDER].fill(0.0);
        ctrl.ltp_red_cod_gain = 0.0;
        st.sum_log_gain_q7 = 0;
    }
    let min_inv_gain = if st.first_frame_after_reset {
        1.0f32 / 1e2f32
    } else {
        let m = 2f64.powf((ctrl.ltp_red_cod_gain / 3.0f32) as f64) as f32 / 1e4f32;
        m / crate::arch::mathops::madd(0.75f32, ctrl.coding_quality, 0.25f32, crate::arch::stock_x86::silk_fused())
    };
    let mut nlsf = [0i16; MAX_LPC_ORDER];
    find_lpc(st, &mut nlsf, &lpc_in_pre, min_inv_gain);
    let prev = st.prev_nlsfq_q15;
    let mut pc_q12 = [[0i16; MAX_LPC_ORDER]; 2];
    super::nlsf::process_nlsfs(st, &mut pc_q12, &mut nlsf, &prev);
    for j in 0..2 {
        for i in 0..order {
            ctrl.pred_coef[j][i] = pc_q12[j][i] as f32 * (1.0f32 / 4096.0);
        }
    }
    residual_energy(&mut ctrl.res_nrg, &lpc_in_pre, &ctrl.pred_coef, &ctrl.gains, sub, nb, order);
    st.prev_nlsfq_q15 = nlsf;
}
