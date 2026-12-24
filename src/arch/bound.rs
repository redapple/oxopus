//! Exact mode: decisions from fast sums with an error bound.
//!
//! Plain-C libopus adds its floats one after the other, and exact mode has to return those very
//! sums. Where a sum is only compared with something, its value does not matter, just the outcome:
//! the sum in SIMD lanes plus a bound on how far the serial one can be from it usually decides,
//! and the caller computes the serial sum when it does not.
//!
//! The bound: a sum of `n` products in any order is within `g * sum |x[i] * y[i]|` of the true
//! value, `g = (n + 1) * 2^-24 / (1 - (n + 1) * 2^-24)`; so two orders differ by at most twice
//! that, and `sum |x * y| <= |x| |y|` (Cauchy-Schwarz). [`REL`] covers that and the rounding of
//! the comparisons themselves up to `n = MAX_N`. NaN or infinite sums decide nothing.

use crate::arch::cpu;

/// Longest sums the callers may bound with [`REL`].
pub(crate) const MAX_N: usize = 5760;
/// Relative distance of two orders of summation (`2 * 5761 * 2^-24 = 6.9e-4`), with room.
pub(crate) const REL: f32 = 1e-3;
/// The same for sums of at most 1024 terms (`1.23e-4`).
pub(crate) const REL_1K: f32 = 1.6e-4;

/// Whether to decide this way: only exact mode has serial sums to avoid.
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if OFF.with(|o| o.get()) {
        return false;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        !crate::arch::stock::reassociated() && cpu::baseline_simd()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// [`enabled`] for sums over a whole frame: also in stock arm64 mode, whose
/// inner products run one chain of four lanes, a quarter of what the CPU can do.
#[inline]
pub(crate) fn enabled_long() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(test)]
        if OFF.with(|o| o.get()) {
            return false;
        }
        cpu::neon()
    }
    #[cfg(not(target_arch = "aarch64"))]
    enabled()
}

/// `lhs > rhs` for values known to within `err` in total; `None` when that does not decide.
#[inline(always)]
pub(crate) fn greater(lhs: f32, rhs: f32, err: f32) -> Option<bool> {
    let d = lhs - rhs;
    if d > err {
        Some(true)
    } else if d < -err {
        Some(false)
    } else {
        None // NaN included
    }
}

/// The kernels, once per instruction set. The vectors are explicit: LLVM leaves a sum into a
/// lane array scalar. `$w` lanes a vector, `$u` accumulators (`$u2` where there are two sums),
/// blocks of that many vectors, then single vectors, then (as a last, zero-padded vector) the rest.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! kernels {
    ($features:literal, $w:literal, $u:literal, $u2:literal, $v:ident) => {
        /// `$step` for each whole vector (its offset, one of `$q` accumulators), `$rest` for what is left.
        macro_rules! drive {
            ($n:expr, $q:literal, |$i:ident, $k:ident| $step:expr, |$r:ident| $rest:expr) => {{
                let n: usize = $n;
                let mut at = 0;
                while at + $w * $q <= n {
                    for $k in 0..$q {
                        let $i = at + $w * $k;
                        $step;
                    }
                    at += $w * $q;
                }
                while at + $w <= n {
                    let ($i, $k) = (at, 0);
                    $step;
                    at += $w;
                }
                if at < n {
                    let $r = at;
                    $rest;
                }
            }};
        }

        /// The last `x.len() - at < $w` elements, zeros after them.
        #[inline]
        #[target_feature(enable = $features)]
        fn rest(x: &[f32], at: usize) -> $v::V {
            let mut t = [0.0f32; $w];
            for (t, x) in t.iter_mut().zip(&x[at..]) {
                *t = *x;
            }
            // SAFETY: `t` has `$w` elements.
            unsafe { $v::load(t.as_ptr()) }
        }

        #[inline]
        #[target_feature(enable = $features)]
        fn total<const N: usize>(a: [$v::V; N]) -> f32 {
            let mut s = a[0];
            for v in &a[1..] {
                s = $v::add(s, *v);
            }
            $v::sum(s)
        }

        /// # Safety
        /// The target features; `x.len() == y.len()`.
        #[target_feature(enable = $features)]
        pub(super) unsafe fn dot(x: &[f32], y: &[f32]) -> f32 {
            let mut a = [$v::zero(); $u];
            drive!(
                x.len(),
                $u,
                |i, k| a[k] = $v::mul_add($v::load(x.as_ptr().add(i)), $v::load(y.as_ptr().add(i)), a[k]),
                |r| a[0] = $v::mul_add(rest(x, r), rest(y, r), a[0])
            );
            total(a)
        }

        /// One accumulator a sum: eight of them keep the multipliers busy, and `x` is loaded once.
        ///
        /// # Safety
        /// The target features; every `y` as long as `x`.
        #[target_feature(enable = $features)]
        pub(super) unsafe fn dots8(x: &[f32], y: &[&[f32]; 8]) -> [f32; 8] {
            let mut a = [$v::zero(); 8];
            let mut at = 0;
            while at + $w <= x.len() {
                let xv = $v::load(x.as_ptr().add(at));
                for (a, y) in a.iter_mut().zip(y) {
                    *a = $v::mul_add(xv, $v::load(y.as_ptr().add(at)), *a);
                }
                at += $w;
            }
            if at < x.len() {
                let xv = rest(x, at);
                for (a, y) in a.iter_mut().zip(y) {
                    *a = $v::mul_add(xv, rest(y, at), *a);
                }
            }
            let mut s = [0.0; 8];
            for (s, a) in s.iter_mut().zip(a) {
                *s = $v::sum(a);
            }
            s
        }

        /// # Safety
        /// The target features.
        #[target_feature(enable = $features)]
        pub(super) unsafe fn sum_abs(x: &[f32]) -> f32 {
            let mut a = [$v::zero(); $u];
            drive!(
                x.len(),
                $u,
                |i, k| a[k] = $v::add(a[k], $v::abs($v::load(x.as_ptr().add(i)))),
                |r| a[0] = $v::add(a[0], $v::abs(rest(x, r)))
            );
            total(a)
        }

        /// # Safety
        /// The target features; `x.len() == y.len()`.
        #[target_feature(enable = $features)]
        pub(super) unsafe fn dot_abs(x: &[f32], y: &[f32]) -> (f32, f32) {
            let (mut a, mut b) = ([$v::zero(); $u2], [$v::zero(); $u2]);
            macro_rules! step {
                ($x:expr, $y:expr, $k:expr) => {{
                    let p = $v::mul($x, $y);
                    a[$k] = $v::add(a[$k], p);
                    b[$k] = $v::add(b[$k], $v::abs(p));
                }};
            }
            drive!(
                x.len(),
                $u2,
                |i, k| step!($v::load(x.as_ptr().add(i)), $v::load(y.as_ptr().add(i)), k),
                |r| step!(rest(x, r), rest(y, r), 0)
            );
            (total(a), total(b))
        }
    };
}

/// One-instruction wrappers, so that the kernels read the same for both.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! ops {
    ($features:literal, $($name:ident($($arg:ident),*) = $e:expr;)*) => {
        $(#[inline]
        #[target_feature(enable = $features)]
        pub(super) fn $name($($arg: V),*) -> V {
            $e
        })*
    };
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    mod v {
        use std::arch::x86_64::*;
        pub(super) type V = __m256;
        ops! { "avx2",
            zero() = _mm256_setzero_ps();
            add(a, b) = _mm256_add_ps(a, b);
            mul(a, b) = _mm256_mul_ps(a, b);
            mul_add(a, b, c) = _mm256_add_ps(_mm256_mul_ps(a, b), c);
            abs(a) = _mm256_andnot_ps(_mm256_set1_ps(-0.0), a);
        }
        /// # Safety
        /// AVX2; eight readable floats at `p`.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn load(p: *const f32) -> V {
            _mm256_loadu_ps(p)
        }
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn sum(a: V) -> f32 {
            let q = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let d = _mm_add_ps(q, _mm_movehl_ps(q, q));
            _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps::<1>(d, d)))
        }
    }
    kernels!("avx2", 8, 4, 2, v);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    mod v {
        use std::arch::aarch64::*;
        pub(super) type V = float32x4_t;
        ops! { "neon",
            zero() = vdupq_n_f32(0.0);
            add(a, b) = vaddq_f32(a, b);
            mul(a, b) = vmulq_f32(a, b);
            mul_add(a, b, c) = vfmaq_f32(c, a, b);
            abs(a) = vabsq_f32(a);
        }
        /// # Safety
        /// Four readable floats at `p`.
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) unsafe fn load(p: *const f32) -> V {
            vld1q_f32(p)
        }
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) fn sum(a: V) -> f32 {
            vaddvq_f32(a)
        }
    }
    kernels!("neon", 4, 8, 4, v);
}

/// Calls the kernel this CPU has, or evaluates the plain serial sum.
macro_rules! dispatch {
    ($kernel:ident ($($arg:expr),*), $plain:expr) => {{
        #[cfg(target_arch = "x86_64")]
        if cpu::avx2() {
            // SAFETY: AVX2 checked; equal lengths asserted by the caller.
            return unsafe { avx2::$kernel($($arg),*) };
        }
        #[cfg(target_arch = "aarch64")]
        if cpu::neon() {
            // SAFETY: NEON is baseline; equal lengths asserted by the caller.
            return unsafe { neon::$kernel($($arg),*) };
        }
        $plain
    }};
}

/// `sum x[i] * y[i]`, summed in lanes.
#[inline]
pub(crate) fn dot(x: &[f32], y: &[f32]) -> f32 {
    assert!(x.len() == y.len() && x.len() <= MAX_N);
    dispatch!(dot(x, y), x.iter().zip(y).fold(0.0, |s, (x, y)| s + x * y))
}

/// `out[k] = sum_i x[i] * buf[starts[k] + i]`, summed in lanes, several at a time.
pub(crate) fn dots(x: &[f32], buf: &[f32], starts: &[usize], out: &mut [f32]) {
    fn eight(x: &[f32], y: &[&[f32]; 8]) -> [f32; 8] {
        dispatch!(dots8(x, y), y.map(|y| dot(x, y)))
    }
    assert!(x.len() <= MAX_N && starts.len() == out.len());
    let window = |s: usize| &buf[s..s + x.len()];
    for (starts, out) in starts.chunks(8).zip(out.chunks_mut(8)) {
        if starts.len() < 4 {
            for (o, &s) in out.iter_mut().zip(starts) {
                *o = dot(x, window(s));
            }
        } else {
            // the last few again where there are fewer than eight
            let y: [&[f32]; 8] = std::array::from_fn(|k| window(starts[k.min(starts.len() - 1)]));
            out.copy_from_slice(&eight(x, &y)[..starts.len()]);
        }
    }
}

/// `p[i] = sum x[..i]^2`: the energy of any window is a difference of two of these, to within
/// about `x.len() / 2 * 2^-24` of `p[x.len()]`.
pub(crate) fn prefix_energies(x: &[f32], p: &mut [f32]) {
    assert!(p.len() == x.len() + 1 && x.len() <= MAX_N);
    p[0] = 0.0;
    #[allow(unused_mut)]
    let mut at = 0;
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline; four elements from `at` in `x`, from `at + 1` in `p`.
    unsafe {
        use std::arch::x86_64::*;
        let mut carry = _mm_setzero_ps();
        while at + 4 <= x.len() {
            let v = _mm_loadu_ps(x.as_ptr().add(at));
            let s = _mm_mul_ps(v, v);
            let s = _mm_add_ps(s, _mm_castsi128_ps(_mm_slli_si128::<4>(_mm_castps_si128(s))));
            let s = _mm_add_ps(s, _mm_movelh_ps(_mm_setzero_ps(), s));
            let r = _mm_add_ps(s, carry);
            _mm_storeu_ps(p.as_mut_ptr().add(at + 1), r);
            // the carry chain is one add a block, on the block's total
            carry = _mm_add_ps(carry, _mm_shuffle_ps::<0xff>(s, s));
            at += 4;
        }
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline; four elements from `at` in `x`, from `at + 1` in `p`.
    unsafe {
        use std::arch::aarch64::*;
        let zero = vdupq_n_f32(0.0);
        let mut carry = zero;
        while at + 4 <= x.len() {
            let v = vld1q_f32(x.as_ptr().add(at));
            let s = vmulq_f32(v, v);
            let s = vaddq_f32(s, vextq_f32::<3>(zero, s));
            let s = vaddq_f32(s, vextq_f32::<2>(zero, s));
            vst1q_f32(p.as_mut_ptr().add(at + 1), vaddq_f32(s, carry));
            // the carry chain is one add a block, on the block's total
            carry = vaddq_f32(carry, vdupq_laneq_f32::<3>(s));
            at += 4;
        }
    }
    for i in at..x.len() {
        p[i + 1] = p[i] + x[i] * x[i];
    }
}

/// `sum |x[i]|`, summed in lanes.
#[inline]
pub(crate) fn sum_abs(x: &[f32]) -> f32 {
    assert!(x.len() <= MAX_N);
    dispatch!(sum_abs(x), x.iter().fold(0.0, |s, x| s + x.abs()))
}

/// `(sum x[i] * y[i], sum |x[i] * y[i]|)`, summed in lanes: the second bounds the error of the
/// first more tightly than the norms.
#[inline]
pub(crate) fn dot_abs(x: &[f32], y: &[f32]) -> (f32, f32) {
    assert!(x.len() == y.len() && x.len() <= MAX_N);
    dispatch!(dot_abs(x, y), x.iter().zip(y).fold((0.0, 0.0), |(s, t), (x, y)| (s + x * y, t + (x * y).abs())))
}

/// Whether every kernel of this module is there, whatever the mode: for the callers whose bounds
/// hold for stock libopus's sums as well.
#[inline]
pub(crate) fn enabled_any_mode() -> bool {
    #[cfg(test)]
    if OFF.with(|o| o.get()) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        crate::arch::stock_x86::supported() && cpu::baseline_simd()
    }
    #[cfg(target_arch = "aarch64")]
    {
        cpu::neon()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// `out[i] = sum_j x[j] * y[i + j]` with fused multiply-adds (one rounding less per term, so within
/// the same bound), as many lags side by side as keep both multipliers busy. The last block
/// overlaps the one before. Only where
/// [`enabled_any_mode`], for 64 lags or more.
pub(crate) fn xcorr(x: &[f32], y: &[f32], out: &mut [f32]) {
    assert!(!out.is_empty() && y.len() >= out.len() - 1 + x.len());
    #[cfg(target_arch = "x86_64")]
    {
        assert!(out.len() >= 64 && crate::arch::stock_x86::supported());
        // SAFETY: AVX2 and FMA checked, lengths asserted.
        unsafe { xcorr_fma(x, y, out) }
    }
    #[cfg(target_arch = "aarch64")]
    {
        assert!(out.len() >= 64);
        // SAFETY: NEON is baseline, lengths asserted.
        unsafe { xcorr_neon(x, y, out) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    unreachable!()
}

/// # Safety
/// AVX2 and FMA; `out.len() >= 64`, `y.len() >= out.len() - 1 + x.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn xcorr_fma(x: &[f32], y: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut i = 0;
    loop {
        let mut a = [_mm256_setzero_ps(); 8];
        for (j, &xj) in x.iter().enumerate() {
            let xv = _mm256_set1_ps(xj);
            let p = y.as_ptr().add(i + j);
            for (k, a) in a.iter_mut().enumerate() {
                *a = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p.add(8 * k)), *a);
            }
        }
        for (k, a) in a.iter().enumerate() {
            _mm256_storeu_ps(out.as_mut_ptr().add(i + 8 * k), *a);
        }
        if i + 64 == out.len() {
            return;
        }
        i = (i + 64).min(out.len() - 64);
    }
}

/// 64 lags a pass, sixteen accumulators, each load of `y` shared by eight of them (opus1's idea):
/// accumulator `g` holds lags `4g..4g + 4`, and where it is at block `m - g` of `x` (four values),
/// the `y` it needs starts at `4g + 4(m - g) = 4m`, the same for all. One load for eight
/// multiply-adds instead of one each, and twice the accumulators keep the multipliers busy
/// whatever a load that crosses a cache line does.
///
/// # Safety
/// `out.len() >= 64`, `y.len() >= out.len() - 1 + x.len()`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn xcorr_neon(x: &[f32], y: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    /// Step `m` for the groups `g` in `$groups`: block `m - g` of `x`.
    macro_rules! block {
        ($a:ident, $b:ident, $xp:ident, $yp:ident, $m:expr, $groups:expr) => {{
            let m: usize = $m;
            let mut xs = [vdupq_n_f32(0.0); 8];
            for g in $groups {
                xs[g] = vld1q_f32($xp.add(4 * (m - g)));
            }
            macro_rules! step {
                ($t:literal) => {
                    let (v, w) = (vld1q_f32($yp.add(4 * m + $t)), vld1q_f32($yp.add(4 * m + 32 + $t)));
                    for g in $groups {
                        $a[g] = vfmaq_laneq_f32::<$t>($a[g], v, xs[g]);
                        $b[g] = vfmaq_laneq_f32::<$t>($b[g], w, xs[g]);
                    }
                };
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
        }};
    }
    let blocks = x.len() / 4;
    let mut i = 0;
    loop {
        // group `g` reads `y` up to `4 * blocks + 4g + 3`, as far as its last lag needs
        let (xp, yp) = (x.as_ptr(), y.as_ptr().add(i));
        let (mut a, mut b) = ([vdupq_n_f32(0.0); 8], [vdupq_n_f32(0.0); 8]);
        for m in 0..blocks + 7 {
            if (7..blocks).contains(&m) {
                continue;
            }
            block!(a, b, xp, yp, m, (m + 1).saturating_sub(blocks)..(m + 1).min(8));
        }
        for m in 7..blocks {
            block!(a, b, xp, yp, m, 0..8);
        }
        for j in 4 * blocks..x.len() {
            let xv = vdupq_n_f32(*xp.add(j));
            for g in 0..8 {
                a[g] = vfmaq_f32(a[g], xv, vld1q_f32(yp.add(j + 4 * g)));
                b[g] = vfmaq_f32(b[g], xv, vld1q_f32(yp.add(j + 4 * g + 32)));
            }
        }
        for g in 0..8 {
            vst1q_f32(out.as_mut_ptr().add(i + 4 * g), a[g]);
            vst1q_f32(out.as_mut_ptr().add(i + 4 * g + 32), b[g]);
        }
        if i + 64 == out.len() {
            return;
        }
        i = (i + 64).min(out.len() - 64);
    }
}

#[cfg(test)]
thread_local!(static OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// Runs `f` with every decision taken from the serial sums.
#[cfg(test)]
pub(crate) fn without<R>(f: impl FnOnce() -> R) -> R {
    OFF.with(|o| o.set(true));
    let r = f();
    OFF.with(|o| o.set(false));
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every lag is there and within the bound, whatever the lengths leave over.
    #[test]
    fn xcorr_matches_serial() {
        if !enabled_any_mode() {
            return;
        }
        let mut seed = 21u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for n in [1usize, 3, 4, 15, 30, 32, 35, 60, 120, 121, 122, 240] {
            for lags in [64usize, 65, 127, 128, 200, 244, 256] {
                let x: Vec<f32> = (0..n).map(|_| rnd()).collect();
                let y: Vec<f32> = (0..n + lags - 1).map(|_| rnd()).collect();
                let mut out = vec![f32::NAN; lags];
                xcorr(&x, &y, &mut out);
                for (l, o) in out.iter().enumerate() {
                    let y = &y[l..l + n];
                    let err = REL_1K * (dot(&x, &x) * dot(y, y)).sqrt();
                    assert!((o - crate::arch::mathops::inner_prod(&x, y)).abs() <= err, "n {n} lags {lags} lag {l}");
                }
            }
        }
    }

    /// The serial sums stay within the bounds the callers rely on.
    #[test]
    fn serial_sums_are_within_the_bound() {
        let mut seed = 9u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for n in [1usize, 7, 16, 120, 176, 480, 960, 1024, 1920, 5760] {
            for trial in 0..200 {
                // all of one sign and nearly equal is the worst case for a running sum
                let f = |r: f32| if trial % 3 == 0 { 0.7 + 0.01 * r } else { r * 1e4 };
                let x: Vec<f32> = (0..n).map(|_| f(rnd())).collect();
                let y: Vec<f32> = (0..n).map(|_| f(rnd())).collect();
                let rel = if n <= 1024 { REL_1K } else { REL };
                let norm = (dot(&x, &x) as f64 * dot(&y, &y) as f64).sqrt() as f32;
                let serial = crate::arch::mathops::inner_prod(&x, &y);
                assert!((serial - dot(&x, &y)).abs() <= rel * norm, "dot n {n} trial {trial}");
                let serial: f32 = x.iter().fold(0.0, |s, v| s + v.abs());
                assert!((serial - sum_abs(&x)).abs() <= rel * serial, "abs n {n} trial {trial}");
            }
        }
        assert_eq!(greater(1.0, 0.5, 0.1), Some(true));
        assert_eq!(greater(0.5, 1.0, 0.1), Some(false));
        assert_eq!(greater(1.0, 1.05, 0.1), None);
        assert_eq!(greater(f32::NAN, 1.0, 0.1), None);
    }
}
