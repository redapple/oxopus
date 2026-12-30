//! The float Burg update and the autocorrelations on x86-64 (AVX2), exact: the counterpart of
//! `burg_neon.rs`. Sums that do not depend on each other run side by side, each in the order of the C
//! loops; the code is plain Rust in a shape that vectorises, compiled for AVX2.

/// Longest input of [`lagged_products`].
pub(super) const MAX_LEN: usize = 640;
const NB: usize = 4;
const MAX_D: usize = 16;

/// `out[j] = silk_inner_product_FLP(x, x + lag + j, n - lag - j)` for each `j`.
pub(super) fn lagged_products(out: &mut [f64], x: &[f32], lag: usize, n: usize) {
    assert!(crate::arch::cpu::avx2());
    // SAFETY: AVX2 checked.
    unsafe { lagged_products_avx2(out, x, lag, n) }
}

#[target_feature(enable = "avx2")]
fn lagged_products_avx2(out: &mut [f64], x: &[f32], lag: usize, n: usize) {
    let x = &x[..n];
    assert!(n <= MAX_LEN && lag + out.len() <= n + 1);
    let mut xd = [0f64; MAX_LEN];
    for (d, &v) in xd.iter_mut().zip(x) {
        *d = v as f64;
    }
    let xd = &xd[..n];
    let mut first = lag;
    let (eights, rest) = out.as_chunks_mut::<8>();
    for c in eights {
        lags::<8>(c, xd, first);
        first += 8;
    }
    for o in rest {
        *o = finish(xd, first, 0, 0.0);
        first += 1;
    }
}

/// The products at `lag` from sample `i` (a multiple of 4) on, added to `r` in groups of four, then one by one.
#[inline(always)]
fn finish(xd: &[f64], lag: usize, i: usize, mut r: f64) -> f64 {
    let a = &xd[i..xd.len() - lag];
    let b = &xd[i + lag..];
    let ((ga, ra), (gb, rb)) = (a.as_chunks::<4>(), b[..a.len()].as_chunks::<4>());
    for (p, q) in ga.iter().zip(gb) {
        r += p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3];
    }
    for (p, q) in ra.iter().zip(rb) {
        r += p * q;
    }
    r
}

/// `L` lags from `lag` on, one per lane.
#[inline(always)]
fn lags<const L: usize>(out: &mut [f64; L], xd: &[f64], lag: usize) {
    let groups = xd.len().saturating_sub(lag + L - 1) / 4;
    let mut r = [0f64; L];
    for (a, b) in xd.as_chunks::<4>().0[..groups].iter().zip(xd[lag..].windows(L + 3).step_by(4)) {
        let mut s: [f64; L] = std::array::from_fn(|j| a[0] * b[j]);
        for i in 1..4 {
            for j in 0..L {
                s[j] += a[i] * b[i + j];
            }
        }
        for j in 0..L {
            r[j] += s[j];
        }
    }
    for (j, (o, r)) in out.iter_mut().zip(r).enumerate() {
        *o = finish(xd, lag + j, 4 * groups, r);
    }
}

/// The samples at one end of every subframe, sample `j` counted from that end: by row for the sums
/// over the taps, and reversed per subframe for the sums over the subframes.
pub(super) struct Rows {
    d: [[f64; NB]; MAX_D],
    rev: [[f32; MAX_D]; NB],
    rev_d: [[f64; MAX_D]; NB],
}

impl Rows {
    pub(super) fn new(nb: usize, order: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        assert!(crate::arch::cpu::avx2());
        let mut r = Rows { d: [[0.0; NB]; MAX_D], rev: [[0.0; MAX_D]; NB], rev_d: [[0.0; MAX_D]; NB] };
        for s in 0..nb {
            for j in 0..order {
                let v = at(s, j);
                r.d[j][s] = v as f64;
                r.rev[s][MAX_D - 1 - j] = v;
                r.rev_d[s][MAX_D - 1 - j] = v as f64;
            }
        }
        r
    }

    /// Step `n`: `c[k] -= x[n] * x[n-k-1]` (the product in float), `t = x[n] + sum x[n-k-1] * af[k]`,
    /// then `ca[k] -= t * x[n-k]`, over the subframes in their order. Without `FOUR` only the first two.
    pub(super) fn update<const FOUR: bool>(&self, n: usize, c: &mut [f64; 24], af: &[f64; 24], ca: &mut [f64; 25]) {
        // SAFETY: `new` checked AVX2.
        unsafe { self.update_avx2(n, if FOUR { 4 } else { 2 }, c, af, ca) }
    }

    #[target_feature(enable = "avx2")]
    fn update_avx2(&self, n: usize, nb: usize, c: &mut [f64; 24], af: &[f64; 24], ca: &mut [f64; 25]) {
        assert!(n < MAX_D);
        let mut t = self.d[n];
        for (x, a) in self.d[..n].iter().rev().zip(af) {
            for s in 0..NB {
                t[s] += x[s] * a;
            }
        }
        for s in 0..nb {
            let x = &self.rev[s][MAX_D - 1 - n..];
            let xn = x[0];
            for (c, x) in c.iter_mut().zip(&x[1..]) {
                *c -= (xn * x) as f64;
            }
            for (ca, x) in ca.iter_mut().zip(&self.rev_d[s][MAX_D - 1 - n..]) {
                *ca -= t[s] * x;
            }
        }
    }
}
