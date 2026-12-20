//! Encoder fast mode on aarch64 (EXPERIMENTAL, not bit-exact with any libopus
//! build): the NEON counterpart of the x86 fast mode. Where x86 fast mode runs
//! the stock x86 libopus kernels, this runs reassociated FMA sums (eight lanes);
//! the serial IIR chains use the same blocked linear-recurrence scan as
//! `fft_avx2::lin_rec2`, with `vfmaq` in place of `vfmadd`. Only entered while
//! `stock_x86::fast()` holds; exact mode never calls into this module.

use std::arch::aarch64::*;

#[inline(always)]
unsafe fn hsum(a: float32x4_t, b: float32x4_t) -> f32 {
    vaddvq_f32(vaddq_f32(a, b))
}

/// `sum x[i] * y[i]` over `min(len)` terms, eight FMA lanes.
pub fn inner_prod(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    // SAFETY: NEON is baseline; every load is within `n`.
    unsafe {
        let (xp, yp) = (x.as_ptr(), y.as_ptr());
        let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i + 16 <= n {
            a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), vld1q_f32(yp.add(i)));
            a1 = vfmaq_f32(a1, vld1q_f32(xp.add(i + 4)), vld1q_f32(yp.add(i + 4)));
            a2 = vfmaq_f32(a2, vld1q_f32(xp.add(i + 8)), vld1q_f32(yp.add(i + 8)));
            a3 = vfmaq_f32(a3, vld1q_f32(xp.add(i + 12)), vld1q_f32(yp.add(i + 12)));
            i += 16;
        }
        while i + 4 <= n {
            a0 = vfmaq_f32(a0, vld1q_f32(xp.add(i)), vld1q_f32(yp.add(i)));
            i += 4;
        }
        let mut s = hsum(vaddq_f32(a0, a2), vaddq_f32(a1, a3));
        while i < n {
            s = x[i].mul_add(y[i], s);
            i += 1;
        }
        s
    }
}

/// `sum x[i] * y[i]` in f64 (the SILK analysis' `silk_inner_product_FLP`), eight FMA lanes: the
/// f32 products are exact in f64, so only the summation order differs from the serial loop.
pub fn dot_f64(x: &[f32], y: &[f32]) -> f64 {
    let n = x.len().min(y.len());
    // SAFETY: NEON is baseline; every load is within `n`.
    unsafe {
        let (xp, yp) = (x.as_ptr(), y.as_ptr());
        let z = vdupq_n_f64(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let mut i = 0;
        while i + 8 <= n {
            let (xa, ya) = (vld1q_f32(xp.add(i)), vld1q_f32(yp.add(i)));
            let (xb, yb) = (vld1q_f32(xp.add(i + 4)), vld1q_f32(yp.add(i + 4)));
            a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(xa)), vcvt_f64_f32(vget_low_f32(ya)));
            a1 = vfmaq_f64(a1, vcvt_high_f64_f32(xa), vcvt_high_f64_f32(ya));
            a2 = vfmaq_f64(a2, vcvt_f64_f32(vget_low_f32(xb)), vcvt_f64_f32(vget_low_f32(yb)));
            a3 = vfmaq_f64(a3, vcvt_high_f64_f32(xb), vcvt_high_f64_f32(yb));
            i += 8;
        }
        let mut s = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
        while i < n {
            s = (x[i] as f64).mul_add(y[i] as f64, s);
            i += 1;
        }
        s
    }
}

/// `(sum x*y01, sum x*y02)`, eight FMA lanes each.
pub fn dual_inner_prod(x: &[f32], y01: &[f32], y02: &[f32]) -> (f32, f32) {
    let n = x.len().min(y01.len()).min(y02.len());
    // SAFETY: NEON is baseline; every load is within `n`.
    unsafe {
        let (xp, p1, p2) = (x.as_ptr(), y01.as_ptr(), y02.as_ptr());
        let z = vdupq_n_f32(0.0);
        let (mut a0, mut a1, mut b0, mut b1) = (z, z, z, z);
        let mut i = 0;
        while i + 8 <= n {
            let (x0, x1) = (vld1q_f32(xp.add(i)), vld1q_f32(xp.add(i + 4)));
            a0 = vfmaq_f32(a0, x0, vld1q_f32(p1.add(i)));
            a1 = vfmaq_f32(a1, x1, vld1q_f32(p1.add(i + 4)));
            b0 = vfmaq_f32(b0, x0, vld1q_f32(p2.add(i)));
            b1 = vfmaq_f32(b1, x1, vld1q_f32(p2.add(i + 4)));
            i += 8;
        }
        let (mut s1, mut s2) = (hsum(a0, a1), hsum(b0, b1));
        while i < n {
            s1 = x[i].mul_add(y01[i], s1);
            s2 = x[i].mul_add(y02[i], s2);
            i += 1;
        }
        (s1, s2)
    }
}

/// `xcorr[i] = sum_j x[j] * y[i + j]` for `i < max_pitch`, sixteen lags at a time.
pub fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    assert!(x.len() >= len && xcorr.len() >= max_pitch);
    assert!(max_pitch == 0 || y.len() >= max_pitch - 1 + len);
    let mut i = 0;
    // Eight independent FMA chains in every block (FMA latency 4, two or more FMA pipes): blocks of
    // 32 lags have one chain per four lags; narrower blocks (the fine pass asks for 8, the LPC
    // autocorrelation for 5) split `j` between several chains per four lags instead of running one
    // chain or the scalar sums.
    // SAFETY: NEON is baseline; a block of 4K lags at i needs y[i + j + 4K - 1] with j < len and
    // i + 4K <= max_pitch, so the index is at most max_pitch - 1 + len - 1.
    unsafe {
        while i + 32 <= max_pitch {
            xcorr_block::<8, 1>(x, y, xcorr, len, i);
            i += 32;
        }
        if i + 16 <= max_pitch {
            xcorr_block::<4, 2>(x, y, xcorr, len, i);
            i += 16;
        }
        if i + 8 <= max_pitch {
            xcorr_block::<2, 4>(x, y, xcorr, len, i);
            i += 8;
        }
        if i + 4 <= max_pitch {
            xcorr_block::<1, 8>(x, y, xcorr, len, i);
            i += 4;
        }
    }
    while i < max_pitch {
        xcorr[i] = inner_prod(&x[..len], &y[i..i + len]);
        i += 1;
    }
}

/// `xcorr[i..i + 4K]`, `K` vectors of four lags, each summed in `S` chains over `j mod S`.
#[inline(always)]
unsafe fn xcorr_block<const K: usize, const S: usize>(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, i: usize) {
    unsafe {
        let (xp, yp) = (x.as_ptr(), y.as_ptr());
        let mut acc = [[vdupq_n_f32(0.0); K]; S];
        let mut j = 0;
        while j + S <= len {
            for (s, a) in acc.iter_mut().enumerate() {
                let xj = *xp.add(j + s);
                let q = yp.add(i + j + s);
                for (k, v) in a.iter_mut().enumerate() {
                    *v = vfmaq_n_f32(*v, vld1q_f32(q.add(4 * k)), xj);
                }
            }
            j += S;
        }
        while j < len {
            let xj = *xp.add(j);
            let q = yp.add(i + j);
            for (k, v) in acc[0].iter_mut().enumerate() {
                *v = vfmaq_n_f32(*v, vld1q_f32(q.add(4 * k)), xj);
            }
            j += 1;
        }
        let o = xcorr.as_mut_ptr().add(i);
        for k in 0..K {
            let mut v = acc[0][k];
            for a in &acc[1..] {
                v = vaddq_f32(v, a[k]);
            }
            vst1q_f32(o.add(4 * k), v);
        }
    }
}

/// Stride-1 `exp_rotation1` with the recurrence variable fused (scalar FMA).
pub fn rot1_fma(x: &mut [f32], len: usize, c: f32, s: f32) {
    let ms = -s;
    let mut x1 = x[0];
    for i in 0..len - 1 {
        let x2 = x[i + 1];
        let y = s.mul_add(x1, c * x2);
        x[i] = c.mul_add(x1, ms * x2);
        x1 = y;
    }
    x[len - 1] = x1;
    if len < 3 {
        return;
    }
    let mut x2 = x[len - 2];
    for i in (0..=len - 3).rev() {
        let x1 = x[i];
        x[i + 1] = c.mul_add(x2, s * x1);
        x2 = ms.mul_add(x2, c * x1);
    }
    x[0] = x2;
}

/// `s[n] = a1 * s[n-1] + a2 * s[n-2] + u[n]`, `carry = (s[-1], s[-2])`; returns
/// `(s[last], s[last-1])`. Same blocked scheme as `fft_avx2::lin_rec2`: eight
/// outputs per block from a lower-triangular product with the impulse response,
/// only the two carried states chain between blocks. |roots| < 1 assumed.
pub fn lin_rec2(a1: f32, a2: f32, u: &[f32], s: &mut [f32], carry: (f32, f32)) -> (f32, f32) {
    let n = u.len();
    assert!(s.len() >= n);
    let (a1d, a2d) = (a1 as f64, a2 as f64);
    let mut hpad = [0.0f32; 16];
    let (mut h, mut g1, mut g2) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
    for k in 0..8 {
        let p = |v: &[f64; 8], i: isize, m1: f64, m2: f64| -> f64 {
            if i >= 0 {
                v[i as usize]
            } else if i == -1 {
                m1
            } else {
                m2
            }
        };
        let ki = k as isize;
        h[k] = if k == 0 { 1.0 } else { a1d * p(&h, ki - 1, 0.0, 0.0) + a2d * p(&h, ki - 2, 0.0, 0.0) };
        g1[k] = a1d * p(&g1, ki - 1, 1.0, 0.0) + a2d * p(&g1, ki - 2, 1.0, 0.0);
        g2[k] = a1d * p(&g2, ki - 1, 0.0, 1.0) + a2d * p(&g2, ki - 2, 0.0, 1.0);
        hpad[7 + k] = h[k] as f32;
    }
    let g1f: [f32; 8] = std::array::from_fn(|k| g1[k] as f32);
    let g2f: [f32; 8] = std::array::from_fn(|k| g2[k] as f32);
    let mut i = 0;
    let (mut s1, mut s2) = carry;
    // SAFETY: NEON is baseline; block loads stay within i + 8 <= n.
    unsafe {
        let (g1l, g1h) = (vld1q_f32(g1f.as_ptr()), vld1q_f32(g1f.as_ptr().add(4)));
        let (g2l, g2h) = (vld1q_f32(g2f.as_ptr()), vld1q_f32(g2f.as_ptr().add(4)));
        // column j of the 8x8 lower-triangular matrix: h shifted down by j
        let cl: [float32x4_t; 8] = std::array::from_fn(|j| vld1q_f32(hpad.as_ptr().add(7 - j)));
        let ch: [float32x4_t; 8] = std::array::from_fn(|j| vld1q_f32(hpad.as_ptr().add(11 - j)));
        let (mut c1, mut c2) = (vdupq_n_f32(carry.0), vdupq_n_f32(carry.1));
        let (up, sp) = (u.as_ptr(), s.as_mut_ptr());
        while i + 8 <= n {
            let b = up.add(i);
            let b0 = vld1q_f32(b);
            let b1 = vld1q_f32(b.add(4));
            // lanes 0..3 only see inputs 0..3; lanes 4..7 see all eight
            let mut lo = vmulq_laneq_f32::<0>(cl[0], b0);
            let mut hi = vmulq_laneq_f32::<0>(ch[0], b0);
            let mut lo2 = vmulq_laneq_f32::<1>(cl[1], b0);
            let mut hi2 = vmulq_laneq_f32::<1>(ch[1], b0);
            lo = vfmaq_laneq_f32::<2>(lo, cl[2], b0);
            hi = vfmaq_laneq_f32::<2>(hi, ch[2], b0);
            lo2 = vfmaq_laneq_f32::<3>(lo2, cl[3], b0);
            hi2 = vfmaq_laneq_f32::<3>(hi2, ch[3], b0);
            hi = vfmaq_laneq_f32::<0>(hi, ch[4], b1);
            hi2 = vfmaq_laneq_f32::<1>(hi2, ch[5], b1);
            hi = vfmaq_laneq_f32::<2>(hi, ch[6], b1);
            hi2 = vfmaq_laneq_f32::<3>(hi2, ch[7], b1);
            let pl = vaddq_f32(lo, lo2);
            let ph = vaddq_f32(hi, hi2);
            let vl = vfmaq_f32(vfmaq_f32(pl, g2l, c2), g1l, c1);
            let vh = vfmaq_f32(vfmaq_f32(ph, g2h, c2), g1h, c1);
            vst1q_f32(sp.add(i), vl);
            vst1q_f32(sp.add(i + 4), vh);
            c1 = vdupq_laneq_f32::<3>(vh);
            c2 = vdupq_laneq_f32::<2>(vh);
            i += 8;
        }
        if i > 0 {
            s1 = vgetq_lane_f32::<0>(c1);
            s2 = vgetq_lane_f32::<0>(c2);
        }
    }
    while i < n {
        let v = a1.mul_add(s1, a2.mul_add(s2, u[i]));
        s[i] = v;
        s2 = s1;
        s1 = v;
        i += 1;
    }
    (s1, s2)
}

/// Long bands: stride-1 `exp_rotation1` with both carried recurrences as blocked scans.
pub fn rot1_scan(x: &mut [f32], c: f32, s: f32) {
    let len = x.len();
    debug_assert!((2..=1024).contains(&len));
    crate::arch::fast::with_scratch(|sc| {
        let (u, t) = sc.split_at_mut(1024);
        for j in 0..len - 1 {
            u[j] = c * x[j + 1];
        }
        lin_rec2(s, 0.0, &u[..len - 1], &mut t[..len - 1], (x[0], 0.0));
        let mut prev = x[0];
        for i in 0..len - 1 {
            let nx = c * prev - s * x[i + 1];
            prev = t[i];
            x[i] = nx;
        }
        x[len - 1] = t[len - 2];
        if len < 3 {
            return;
        }
        let m = len - 2;
        for j in 0..m {
            u[j] = c * x[len - 3 - j];
        }
        let x2_0 = x[len - 2];
        lin_rec2(-s, 0.0, &u[..m], &mut t[..m], (x2_0, 0.0));
        for j in 0..m {
            let i = len - 3 - j;
            let before = if j == 0 { x2_0 } else { t[j - 1] };
            x[i + 1] = c * before + s * x[i];
        }
        x[0] = t[m - 1];
    })
}

/// `e[i] = y[2i]^2 + y[2i+1]^2`.
pub fn pair_energy(y: &[f32], e: &mut [f32]) {
    let n = e.len().min(y.len() / 2);
    let mut i = 0;
    // SAFETY: NEON is baseline; loads cover y[2i..2i+8] with i + 4 <= n.
    unsafe {
        while i + 4 <= n {
            let v = vld2q_f32(y.as_ptr().add(2 * i));
            vst1q_f32(e.as_mut_ptr().add(i), vfmaq_f32(vmulq_f32(v.0, v.0), v.1, v.1));
            i += 4;
        }
    }
    while i < n {
        e[i] = y[2 * i] * y[2 * i] + y[2 * i + 1] * y[2 * i + 1];
        i += 1;
    }
}

/// `dst[i] = k * src[n - 1 - i]`.
pub fn rev_scale(src: &[f32], dst: &mut [f32], k: f32) {
    let n = src.len().min(dst.len());
    for i in 0..n {
        dst[i] = k * src[n - 1 - i];
    }
}

/// max(0, max(v)) for finite inputs.
pub fn max_pos(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |m, &x| m.max(x))
}

#[cfg(test)]
mod tests {
    fn rng(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
    }

    #[test]
    fn lin_rec2_matches_f64() {
        let mut seed = 3u32;
        for &(a1, a2) in &[(0.999f32, 0.0f32), (1.0, -0.5), (-0.6074371, 0.0), (0.875, 0.0), (0.3, 0.2)] {
            for n in [0usize, 1, 7, 8, 9, 31, 540, 1080] {
                let u: Vec<f32> = (0..n).map(|_| rng(&mut seed) * 1000.0).collect();
                let mut s = vec![0.0f32; n];
                let c = (rng(&mut seed) * 50.0, rng(&mut seed) * 50.0);
                let last = super::lin_rec2(a1, a2, &u, &mut s, c);
                let (mut p1, mut p2) = (c.0 as f64, c.1 as f64);
                let mut maxerr = 0.0f64;
                for i in 0..n {
                    let v = a1 as f64 * p1 + a2 as f64 * p2 + u[i] as f64;
                    maxerr = maxerr.max((v - s[i] as f64).abs());
                    p2 = p1;
                    p1 = v;
                }
                assert!(maxerr < 1e-2, "a1 {a1} a2 {a2} n {n} err {maxerr}");
                if n > 0 {
                    assert!((last.0 as f64 - p1).abs() < 1e-2);
                }
            }
        }
    }

    #[test]
    fn rot1_scan_close_to_fma() {
        let mut seed = 5u32;
        for len in [2usize, 3, 4, 9, 16, 33, 64, 176] {
            for _ in 0..20 {
                let th = rng(&mut seed) + 0.6;
                let (c, s) = (th.cos(), th.sin());
                let x0: Vec<f32> = (0..len).map(|_| rng(&mut seed)).collect();
                let (mut a, mut b) = (x0.clone(), x0.clone());
                super::rot1_scan(&mut a, c, s);
                super::rot1_fma(&mut b, len, c, s);
                for (p, q) in a.iter().zip(&b) {
                    assert!((p - q).abs() < 1e-4, "len {len}: {p} vs {q}");
                }
            }
        }
    }

    #[test]
    fn sums_close_to_serial() {
        let mut seed = 7u32;
        for n in [0usize, 1, 3, 4, 15, 16, 17, 33, 240, 961] {
            let x: Vec<f32> = (0..n + 40).map(|_| rng(&mut seed)).collect();
            let y: Vec<f32> = (0..n + 70).map(|_| rng(&mut seed)).collect();
            let serial = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&p, &q)| p as f64 * q as f64).sum::<f64>();
            assert!((super::inner_prod(&x[..n], &y[..n]) as f64 - serial(&x[..n], &y[..n])).abs() < 1e-4);
            let (d1, d2) = super::dual_inner_prod(&x[..n], &y[..n], &y[3..n + 3]);
            assert!((d1 as f64 - serial(&x[..n], &y[..n])).abs() < 1e-4);
            assert!((d2 as f64 - serial(&x[..n], &y[3..n + 3])).abs() < 1e-4);
            // every block width (32, 16, 8, 4 lags) and the scalar tail
            for mp in [3usize, 5, 8, 13, 29, 37, 61] {
                let mut xc = vec![0.0f32; mp];
                super::pitch_xcorr(&x, &y, &mut xc, n, mp);
                for i in 0..mp {
                    assert!((xc[i] as f64 - serial(&x[..n], &y[i..i + n])).abs() < 1e-4, "n {n} max_pitch {mp} lag {i}");
                }
            }
        }
    }
}
