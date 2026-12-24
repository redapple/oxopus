//! NEON kernels of the decoder's fast mode (not bit-exact): the stride-1 spreading rotation with
//! fused multiply-adds, and for long bands as blocked linear-recurrence scans.

use std::arch::aarch64::*;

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
/// `(s[last], s[last-1])`. Eight outputs per block from a lower-triangular product with the impulse response,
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

/// Per-thread scratch, so the buffers are not zeroed per call.
fn with_scratch<R>(f: impl FnOnce(&mut [f32]) -> R) -> R {
    thread_local! {
        static S: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(vec![0.0; 2048]);
    }
    S.with(|s| f(&mut s.borrow_mut()))
}

/// Long bands: stride-1 `exp_rotation1` with both carried recurrences as blocked scans.
pub fn rot1_scan(x: &mut [f32], c: f32, s: f32) {
    let len = x.len();
    debug_assert!((2..=1024).contains(&len));
    with_scratch(|sc| {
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
}
