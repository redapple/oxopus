//! NEON kernels of the float Burg analysis (`pred::burg_modified`) and the autocorrelations, exact:
//! every sum adds the same rounded terms in the same order as the C loops. The gain is in running
//! sums that do not depend on each other side by side: lags in [`lagged_products`], subframes in [`Rows`].

use std::arch::aarch64::*;

/// Longest input of [`lagged_products`] (a pitch analysis window, or a subframe with its history).
pub(super) const MAX_LEN: usize = 640;
/// Most subframes, and most filter taps, of [`Rows`].
const NB: usize = 4;
const MAX_D: usize = 16;

/// `out[j] = silk_inner_product_FLP(x, x + lag + j, n - lag - j)` for each `j`.
///
/// The C function adds groups of four products, `r += p0 + p1 + p2 + p3`, then the rest one by one.
/// The groups that all of up to eight lags have run in lanes, one lag per lane; each lag then finishes on its own.
pub(super) fn lagged_products(out: &mut [f64], x: &[f32], lag: usize, n: usize) {
    let x = &x[..n];
    assert!(n <= MAX_LEN && lag + out.len() <= n + 1);
    let mut xd = [0f64; MAX_LEN];
    for (d, &v) in xd.iter_mut().zip(x) {
        *d = v as f64;
    }
    let xd = &xd[..n];
    let mut first = lag;
    let mut chunks = out.chunks_exact_mut(8);
    for c in &mut chunks {
        lags::<4>(c, xd, first);
        first += 8;
    }
    let mut chunks = chunks.into_remainder().chunks_exact_mut(2);
    for c in &mut chunks {
        lags::<1>(c, xd, first);
        first += 2;
    }
    if let [last] = chunks.into_remainder() {
        *last = finish(xd, first, 0, 0.0);
    }
}

/// The products at `lag` from sample `i` (a multiple of 4) on, added to `r`.
#[inline(always)]
fn finish(xd: &[f64], lag: usize, i: usize, mut r: f64) -> f64 {
    let a = &xd[i..xd.len() - lag];
    let b = &xd[i + lag..];
    let (ga, gb) = (a.chunks_exact(4), b[..a.len()].chunks_exact(4));
    let (ra, rb) = (ga.remainder(), gb.remainder());
    for (p, q) in ga.zip(gb) {
        r += p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3];
    }
    for (p, q) in ra.iter().zip(rb) {
        r += p * q;
    }
    r
}

/// `2 * V` lags from `lag` on.
#[inline(always)]
fn lags<const V: usize>(out: &mut [f64], xd: &[f64], lag: usize) {
    let n = xd.len();
    assert!(out.len() == 2 * V);
    // groups of four that the longest lag still has
    let groups = n.saturating_sub(lag + 2 * V - 1) / 4;
    // SAFETY: NEON is baseline on aarch64. The highest load is
    // `xd[4 * groups - 1 + lag + 2 * V - 1]`, below `n` by the choice of `groups`.
    unsafe {
        let mut r = [vdupq_n_f64(0.0); V];
        for g in 0..groups {
            let p = xd.as_ptr().add(4 * g);
            let (a, b) = (vld1q_f64(p), vld1q_f64(p.add(2)));
            let q = p.add(lag);
            for (v, r) in r.iter_mut().enumerate() {
                let q = q.add(2 * v);
                let mut s = vmulq_laneq_f64::<0>(vld1q_f64(q), a);
                s = vaddq_f64(s, vmulq_laneq_f64::<1>(vld1q_f64(q.add(1)), a));
                s = vaddq_f64(s, vmulq_laneq_f64::<0>(vld1q_f64(q.add(2)), b));
                s = vaddq_f64(s, vmulq_laneq_f64::<1>(vld1q_f64(q.add(3)), b));
                *r = vaddq_f64(*r, s);
            }
        }
        for (v, r) in r.iter().enumerate() {
            vst1q_f64(out.as_mut_ptr().add(2 * v), *r);
        }
    }
    for (j, r) in out.iter_mut().enumerate() {
        *r = finish(xd, lag + j, 4 * groups, *r);
    }
}

/// The samples at one end of every subframe: `f[j][s]` is sample `j` of subframe `s` counted from that
/// end, in f32 and f64. Burg's two halves (forward from the starts, backward from the ends) are the
/// same loop over such rows.
pub(super) struct Rows {
    f: [[f32; NB]; MAX_D],
    d: [[f64; NB]; MAX_D],
}

impl Rows {
    /// `at(s, j)`: sample `j < order` of subframe `s < nb`. Subframes past `nb` stay zero.
    pub(super) fn new(nb: usize, order: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        let mut r = Rows { f: [[0.0; NB]; MAX_D], d: [[0.0; NB]; MAX_D] };
        for j in 0..order {
            for s in 0..nb {
                let v = at(s, j);
                r.f[j][s] = v;
                r.d[j][s] = v as f64;
            }
        }
        r
    }

    /// Step `n` of the update for all subframes, in their order:
    /// `c[k] -= x[n] * x[n-k-1]` (the product in float), `t = x[n] + sum x[n-k-1] * af[k]`, then
    /// `ca[k] -= t * x[n-k]`. Without `FOUR` only the first two subframes.
    #[inline(always)]
    pub(super) fn update<const FOUR: bool>(&self, n: usize, c: &mut [f64; 24], af: &[f64; 24], ca: &mut [f64; 25]) {
        assert!(n < MAX_D);
        // SAFETY: NEON is baseline on aarch64; the loads are whole rows (`j <= n < MAX_D`), and the
        // pairs `k, k + 1` stay below `n + 1 <= 16` in arrays of 24 and 25.
        unsafe {
            let xn = vld1q_f32(self.f[n].as_ptr());
            let row = |j: usize| (vld1q_f64(self.d[j].as_ptr()), vld1q_f64(self.d[j].as_ptr().add(2)));
            let (mut t0, mut t1) = row(n);
            let mut k = 0;
            while k < n {
                // two taps (the second of the last pair may be past the end: k + 1 == n)
                let two = k + 1 < n;
                let a = vld1q_f64(af.as_ptr().add(k));
                let (x0, x1) = row(n - k - 1);
                t0 = vaddq_f64(t0, vmulq_laneq_f64::<0>(x0, a));
                if FOUR {
                    t1 = vaddq_f64(t1, vmulq_laneq_f64::<0>(x1, a));
                }
                let p = vmulq_f32(xn, vld1q_f32(self.f[n - k - 1].as_ptr()));
                let q = if two {
                    let (y0, y1) = row(n - k - 2);
                    t0 = vaddq_f64(t0, vmulq_laneq_f64::<1>(y0, a));
                    if FOUR {
                        t1 = vaddq_f64(t1, vmulq_laneq_f64::<1>(y1, a));
                    }
                    vmulq_f32(xn, vld1q_f32(self.f[n - k - 2].as_ptr()))
                } else {
                    vdupq_n_f32(0.0)
                };
                // [tap k, tap k + 1] of subframes 0, 1 and 2, 3
                let (z0, z1) = (vzip1q_f32(p, q), vzip2q_f32(p, q));
                let mut v = vld1q_f64(c.as_ptr().add(k));
                v = vsubq_f64(v, vcvt_f64_f32(vget_low_f32(z0)));
                v = vsubq_f64(v, vcvt_high_f64_f32(z0));
                if FOUR {
                    v = vsubq_f64(v, vcvt_f64_f32(vget_low_f32(z1)));
                    v = vsubq_f64(v, vcvt_high_f64_f32(z1));
                }
                if two {
                    vst1q_f64(c.as_mut_ptr().add(k), v);
                } else {
                    vst1q_lane_f64::<0>(c.as_mut_ptr().add(k), v);
                }
                k += 2;
            }
            let mut k = 0;
            while k <= n {
                let two = k < n;
                let (x0, x1) = row(n - k);
                let (y0, y1) = if two { row(n - k - 1) } else { (x0, x1) };
                let mut v = vld1q_f64(ca.as_ptr().add(k));
                let (p, q) = (vmulq_f64(t0, x0), vmulq_f64(t0, y0));
                v = vsubq_f64(v, vzip1q_f64(p, q));
                v = vsubq_f64(v, vzip2q_f64(p, q));
                if FOUR {
                    let (p, q) = (vmulq_f64(t1, x1), vmulq_f64(t1, y1));
                    v = vsubq_f64(v, vzip1q_f64(p, q));
                    v = vsubq_f64(v, vzip2q_f64(p, q));
                }
                if two {
                    vst1q_f64(ca.as_mut_ptr().add(k), v);
                } else {
                    vst1q_lane_f64::<0>(ca.as_mut_ptr().add(k), v);
                }
                k += 2;
            }
        }
    }
}
