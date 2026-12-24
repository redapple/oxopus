//! The mid/side angle of a split from bounds.
//!
//! libopus adds up two energies one product after the other, takes their square roots, divides and
//! runs an arctangent polynomial, all in `f32`, for an angle that is then rounded to a few steps
//! (`qn`, at most 256). Here the same angle comes from sums in lanes and a shorter chain of
//! operations, with a bound on its distance from the libopus one: where both ends of the interval
//! round to the same step, that is the step libopus gets. The callers run the port when it is not.
//!
//! The bound, with `u = 2^-24` and `f(r) = 2/pi atan(r)`, `r = sqrt(emin / emax)`:
//! - a sum of `n` squares in any order, fused or not, is within `n u` of the true one, relatively
//!   (all terms are positive), so within `(n / 4 + 4) u` for the four lanes here;
//! - `r` halves the errors of the two energies and adds at most three roundings (two roots and a
//!   division), and `f` turns a relative error of `r` into at most `1 / pi` of it, absolutely;
//! - evaluating the polynomial costs less than `4.5 u`: `2.2 u` in the inner sum, which is at most
//!   1/3, and one rounding each for the products, the last sum, the factor and `1 - f`.
//!
//! In all `(0.32 (n + 3 + n / 4 + 4 + 3) + 9) u < (n / 2 + 14) u`. Squares that underflow are
//! `2^-149` each off, nothing next to `emax >= 1e-10`.

use crate::arch::bound;

/// An angle in units of a full turn of `itheta` (0 to 1), known to within `err`.
#[derive(Clone, Copy)]
pub(crate) struct Angle {
    v: f32,
    err: f32,
}

impl Angle {
    /// Of a band split in halves: the energies of `x` and `y`.
    #[inline]
    pub(crate) fn of_split(x: &[f32], y: &[f32]) -> Option<Self> {
        Self::new(x.len(), energies::<false>(x, y)?)
    }

    /// Of a stereo band: the energies of `x + y` and `x - y`.
    #[inline]
    pub(crate) fn of_stereo(x: &[f32], y: &[f32]) -> Option<Self> {
        Self::new(x.len() + 2, energies::<true>(x, y)?)
    }

    #[inline(always)]
    fn new(n: usize, [mid, side]: [f32; 2]) -> Option<Self> {
        // no branch on which is larger: either is as likely
        let (large, small) = if side < mid { (mid, side) } else { (side, mid) };
        // NaN fails too. Below, `celt_atan2p_norm` has a cut-off.
        if !(large > 1e-10 && large < 1e30 && small >= 0.0) {
            return None;
        }
        let f = two_over_pi_atan_sqrt(small / large);
        let v = if side < mid { f } else { 1.0 - f };
        Some(Angle { v, err: (0.5 * n as f32 + 14.0) * (f32::EPSILON / 2.0) })
    }

    /// `(itheta * qn + 8192) >> 14`, for the Q14 `itheta` of libopus.
    #[inline]
    pub(crate) fn quantised(self, qn: i32) -> Option<i32> {
        let [lo, hi] = self.q14().map(|t| (t * qn + 8192) >> 14);
        (lo == hi).then_some(lo)
    }

    /// The Q14 `itheta` itself.
    #[inline]
    pub(crate) fn itheta(self) -> Option<i32> {
        let [lo, hi] = self.q14();
        (lo == hi).then_some(lo)
    }

    /// The Q14 angles at both ends. The Q30 one of libopus is rounded before the shift: half a
    /// unit of 2^-30, covered by the room in `err`.
    #[inline(always)]
    fn q14(self) -> [i32; 2] {
        // the angle is in 0..=1 whatever the error
        let (lo, hi) = ((self.v - self.err).max(0.0), (self.v + self.err).min(1.0));
        [(16384.0 * lo) as i32, (16384.0 * hi) as i32]
    }
}

/// `2/pi atan(sqrt(z))` for `z` in `0..=1`, with the polynomial of `celt_atan_norm`.
#[inline(always)]
fn two_over_pi_atan_sqrt(z: f32) -> f32 {
    // fused where that is one instruction; the bound holds either way
    #[inline(always)]
    fn madd(a: f32, b: f32, c: f32) -> f32 {
        crate::arch::mathops::madd(a, b, c, cfg!(target_arch = "aarch64"))
    }
    let (z2, x) = (z * z, z.sqrt());
    let a = madd(z, 1.99627041816711425781250000000e-01f32, -3.3331659436225891113281250000e-01f32);
    let b = madd(z, 9.79423448443412780761718750000e-02f32, -1.3976582884788513183593750000e-01f32);
    let c = madd(z, 2.30401363223791122436523437500e-02f32, -5.7773590087890625000000000000e-02f32);
    let c = madd(z2, -4.3554059229791164398193359375e-03f32, c);
    let p = madd(z2, madd(z2, c, b), a);
    0.636619772367581f32 * madd(x * z, p, x)
}

/// The sums of squares of `x` and `y`, or of `x + y` and `x - y`, in four lanes.
#[inline(always)]
fn energies<const STEREO: bool>(x: &[f32], y: &[f32]) -> Option<[f32; 2]> {
    if x.len() != y.len() || !bound::enabled_any_mode() {
        return None;
    }
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline.
        let zero = unsafe { vdupq_n_f32(0.0) };
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is baseline.
        let zero = unsafe { _mm_setzero_ps() };
        let (mut e, mut f) = (zero, zero);
        let mut add = |x: &[f32; 4], y: &[f32; 4]| {
            // SAFETY: baseline instructions, four floats at both pointers.
            #[cfg(target_arch = "aarch64")]
            unsafe {
                let (x, y) = (vld1q_f32(x.as_ptr()), vld1q_f32(y.as_ptr()));
                let (x, y) = if STEREO { (vaddq_f32(x, y), vsubq_f32(x, y)) } else { (x, y) };
                e = vfmaq_f32(e, x, x);
                f = vfmaq_f32(f, y, y);
            }
            // SAFETY: baseline instructions, four floats at both pointers.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let (x, y) = (_mm_loadu_ps(x.as_ptr()), _mm_loadu_ps(y.as_ptr()));
                let (x, y) = if STEREO { (_mm_add_ps(x, y), _mm_sub_ps(x, y)) } else { (x, y) };
                e = _mm_add_ps(e, _mm_mul_ps(x, x));
                f = _mm_add_ps(f, _mm_mul_ps(y, y));
            }
        };
        let ((xs, xr), (ys, yr)) = (x.as_chunks::<4>(), y.as_chunks::<4>());
        for (x, y) in xs.iter().zip(ys) {
            add(x, y);
        }
        if !xr.is_empty() {
            let pad = |r: &[f32]| std::array::from_fn(|i| if i < r.len() { r[i] } else { 0.0 });
            add(&pad(xr), &pad(yr));
        }
        // SAFETY: baseline instructions.
        #[cfg(target_arch = "aarch64")]
        let sums = unsafe {
            let s = vpaddq_f32(e, f);
            let s = vpadd_f32(vget_low_f32(s), vget_high_f32(s));
            [vget_lane_f32::<0>(s), vget_lane_f32::<1>(s)]
        };
        // SAFETY: baseline instructions.
        #[cfg(target_arch = "x86_64")]
        let sums = unsafe {
            let s = _mm_add_ps(_mm_unpacklo_ps(e, f), _mm_unpackhi_ps(e, f));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            [_mm_cvtss_f32(s), _mm_cvtss_f32(_mm_shuffle_ps::<1>(s, s))]
        };
        Some(sums)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    None
}
