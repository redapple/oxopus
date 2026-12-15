//! Float math as compiled by libopus without FLOAT_APPROX: the libm double
//! routines, rounded to float.

pub const PI: f64 = 3.1415926535897931;

#[inline]
pub fn celt_exp2(x: f32) -> f32 {
    (0.6931471805599453094f64 * x as f64).exp() as f32
}

#[inline]
pub fn celt_cos_norm(x: f32) -> f32 {
    ((0.5f32 as f64 * PI) * x as f64).cos() as f32
}

#[inline]
pub fn celt_sqrt(x: f32) -> f32 {
    (x as f64).sqrt() as f32
}

#[inline]
pub fn celt_rsqrt(x: f32) -> f32 {
    1.0f32 / celt_sqrt(x)
}

#[inline]
pub fn celt_lcg_rand(seed: u32) -> u32 {
    1664525u32.wrapping_mul(seed).wrapping_add(1013904223)
}

#[inline]
fn frac_mul16(a: i32, b: i32) -> i32 {
    (16384 + (a as i16 as i32) * (b as i16 as i32)) >> 15
}

pub fn bitexact_cos(x: i16) -> i16 {
    let tmp = (4096 + (x as i32) * (x as i32)) >> 13;
    let x2 = tmp as i16 as i32;
    let x2 = (32767 - x2) + frac_mul16(x2, -7651 + frac_mul16(x2, 8277 + frac_mul16(-626, x2)));
    (1 + x2) as i16
}

/// `EC_ILOG`: number of bits needed to represent `x` (0 for 0).
#[inline]
pub fn ilog(x: u32) -> i32 {
    32 - x.leading_zeros() as i32
}

/// `a * b + c`, fused (one rounding) when `fma` is set: the stock arm64 mode's form of a C
/// expression that clang contracts (`crate::stock_x86::arm_fma`), else the plain two roundings.
#[inline(always)]
pub fn madd(a: f32, b: f32, c: f32, fma: bool) -> f32 {
    if fma {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `celt_inner_prod` (float build): one sequential sum, `min(len)` terms.
#[inline]
pub fn inner_prod(x: &[f32], y: &[f32]) -> f32 {
    let mut xy = 0.0f32;
    for (&a, &b) in x.iter().zip(y) {
        xy += a * b;
    }
    xy
}

pub fn bitexact_log2tan(isin: i32, icos: i32) -> i32 {
    let lc = ilog(icos as u32);
    let ls = ilog(isin as u32);
    let icos = icos << (15 - lc);
    let isin = isin << (15 - ls);
    (ls - lc) * (1 << 11) + frac_mul16(isin, frac_mul16(isin, -2597) + 7932)
        - frac_mul16(icos, frac_mul16(icos, -2597) + 7932)
}

pub fn isqrt32(mut val: u32) -> u32 {
    let mut g = 0u32;
    let mut bshift = (ilog(val) - 1) >> 1;
    let mut b = 1u32 << bshift;
    loop {
        let t = ((g << 1) + b) << bshift;
        if t <= val {
            g += b;
            val -= t;
        }
        b >>= 1;
        bshift -= 1;
        if bshift < 0 {
            break;
        }
    }
    g
}

/// `celt_inner_prod` as the active libopus flavour computes it: the serial
/// plain-C sum, or `celt_inner_prod_sse` in the encoder's stock x86 mode
/// (`crate::stock_x86`). Also stands for `celt_inner_prod_norm(_shift)`, which
/// the float build defines as `celt_inner_prod`.
#[inline]
pub fn celt_inner_prod(x: &[f32], y: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if crate::fast::reassociated() {
        return crate::fast::inner_prod(x, y);
    }
    inner_prod(x, y)
}

/// `(celt_inner_prod(a, b), celt_inner_prod(c, d))`. In the plain-C flavour the two serial sums
/// are independent chains of dependent adds, so one loop runs both: each sum still adds its terms
/// in the same order (same bits), but the add latencies overlap. Other flavours call each form.
#[inline]
pub fn celt_inner_prod2(a: &[f32], b: &[f32], c: &[f32], d: &[f32]) -> (f32, f32) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if crate::fast::reassociated() {
        return (celt_inner_prod(a, b), celt_inner_prod(c, d));
    }
    let n = a.len().min(b.len()).min(c.len()).min(d.len());
    let (mut s, mut t) = (0.0f32, 0.0f32);
    for i in 0..n {
        s += a[i] * b[i];
        t += c[i] * d[i];
    }
    // lengths differ only if a caller passes uneven slices: finish each sum on its own
    for (&u, &v) in a.iter().zip(b).skip(n) {
        s += u * v;
    }
    for (&u, &v) in c.iter().zip(d).skip(n) {
        t += u * v;
    }
    (s, t)
}

/// `dual_inner_prod`: `(sum x*y01, sum x*y02)`, plain C or `dual_inner_prod_sse`.
#[inline]
pub fn dual_inner_prod(x: &[f32], y01: &[f32], y02: &[f32]) -> (f32, f32) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if crate::fast::reassociated() {
        return crate::fast::dual_inner_prod(x, y01, y02);
    }
    let (mut a, mut b) = (0.0f32, 0.0f32);
    for i in 0..x.len() {
        a += x[i] * y01[i];
        b += x[i] * y02[i];
    }
    (a, b)
}

/// `!(celt_inner_prod(x, x) < limit) || NaN`, the "ridiculous signal" test of
/// `opus_encode_native`, without the serial sum when the answer is clear.
/// All terms are >= 0 (or NaN), so a lane-wise sum differs from the serial
/// one by a relative error of at most ~`len * 2^-24`; a lane-wise result more
/// than 1% away from `limit` decides the comparison the same way. Inf and NaN
/// propagate in both orders. Otherwise the serial sum decides.
pub fn sumsq_not_below(x: &[f32], limit: f32) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::stock_x86::active() {
        let sum = crate::stock_x86::inner_prod(x, x);
        return !(sum < limit) || sum.is_nan();
    }
    #[cfg(target_arch = "x86_64")]
    if x.len() <= 1 << 14 && crate::cpu::avx2() {
        // SAFETY: AVX2 detected.
        let s = unsafe { sumsq_avx2(x) };
        if s.is_nan() || s == f32::INFINITY {
            return true;
        }
        if s < 0.99f32 * limit {
            return false;
        }
        if s > 1.01f32 * limit {
            return true;
        }
    }
    let sum = inner_prod(x, x);
    !(sum < limit) || sum.is_nan()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sumsq_avx2(x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut a = _mm256_setzero_ps();
    let mut b = _mm256_setzero_ps();
    let n16 = x.len() & !15;
    let mut i = 0;
    while i < n16 {
        let u = _mm256_loadu_ps(x.as_ptr().add(i));
        let v = _mm256_loadu_ps(x.as_ptr().add(i + 8));
        a = _mm256_add_ps(a, _mm256_mul_ps(u, u));
        b = _mm256_add_ps(b, _mm256_mul_ps(v, v));
        i += 16;
    }
    let mut t = [0.0f32; 8];
    _mm256_storeu_ps(t.as_mut_ptr(), _mm256_add_ps(a, b));
    let mut s = t.iter().sum::<f32>();
    for &v in &x[n16..] {
        s += v * v;
    }
    s
}

/// `lrintf` as x86 compiles it (`cvtss2si`, round half to even): out-of-range
/// values and NaN give `i32::MIN`. Avoids the software `rintf` that
/// `f32::round_ties_even` becomes on the baseline x86-64 target.
#[inline(always)]
pub fn lrint(x: f32) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_cvtss_si32, _mm_set_ss};
        // SAFETY: SSE is part of the x86-64 baseline.
        unsafe { _mm_cvtss_si32(_mm_set_ss(x)) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let r = x.round_ties_even();
        if (-2147483648.0..2147483648.0).contains(&r) {
            r as i32
        } else {
            i32::MIN
        }
    }
}

/// `x.round_ties_even() as i32` (saturating, NaN -> 0), through [`lrint`].
#[inline(always)]
pub fn round_even_sat(x: f32) -> i32 {
    let r = lrint(x);
    if r != i32::MIN {
        r
    } else {
        x.round_ties_even() as i32
    }
}

/// `max(|min|, max)` over `s` exactly as libopus's `celt_maxabs16` loop writes
/// it (`mx = mx > v ? mx : v`, starting from 0), including its NaN behaviour.
/// Without NaN the result is order-independent, so the AVX2 path reduces
/// lanes freely and falls back to the scalar loop when it sees a NaN.
pub fn maxabs_seq(s: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if s.len() >= 16 && crate::cpu::avx2() {
        // SAFETY: AVX2 detected.
        if let Some(m) = unsafe { maxabs_avx2(s) } {
            return m;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if s.len() >= 16 && crate::cpu::neon() {
        // SAFETY: NEON is baseline on aarch64.
        if let Some(m) = unsafe { maxabs_neon(s) } {
            return m;
        }
    }
    maxabs_scalar(s)
}

/// NEON counterpart of `maxabs_avx2`: `None` when a NaN is present.
#[cfg(target_arch = "aarch64")]
unsafe fn maxabs_neon(s: &[f32]) -> Option<f32> {
    use std::arch::aarch64::*;
    let mut mx0 = vdupq_n_f32(0.0);
    let mut mx1 = mx0;
    let mut mn0 = mx0;
    let mut mn1 = mx0;
    // all-ones while every value seen so far is ordered (v == v)
    let mut ok = vdupq_n_u32(u32::MAX);
    let n8 = s.len() & !7;
    let mut i = 0;
    while i < n8 {
        let a = vld1q_f32(s.as_ptr().add(i));
        let b = vld1q_f32(s.as_ptr().add(i + 4));
        ok = vandq_u32(ok, vandq_u32(vceqq_f32(a, a), vceqq_f32(b, b)));
        mx0 = vmaxq_f32(mx0, a);
        mx1 = vmaxq_f32(mx1, b);
        mn0 = vminq_f32(mn0, a);
        mn1 = vminq_f32(mn1, b);
        i += 8;
    }
    if vminvq_u32(ok) == 0 {
        return None;
    }
    let mut mx = vmaxvq_f32(vmaxq_f32(mx0, mx1));
    let mut mn = vminvq_f32(vminq_f32(mn0, mn1));
    for &v in &s[n8..] {
        if v.is_nan() {
            return None;
        }
        mx = if mx > v { mx } else { v };
        mn = if mn < v { mn } else { v };
    }
    Some(if mx > -mn { mx } else { -mn })
}

fn maxabs_scalar(s: &[f32]) -> f32 {
    let (mut mx, mut mn) = (0.0f32, 0.0f32);
    for &v in s {
        mx = if mx > v { mx } else { v };
        mn = if mn < v { mn } else { v };
    }
    if mx > -mn {
        mx
    } else {
        -mn
    }
}

/// `None` when a NaN is present (the scalar loop then decides).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn maxabs_avx2(s: &[f32]) -> Option<f32> {
    use std::arch::x86_64::*;
    let mut vmx = _mm256_setzero_ps();
    let mut vmn = _mm256_setzero_ps();
    let mut nan = _mm256_setzero_ps();
    let n8 = s.len() & !7;
    let mut i = 0;
    while i < n8 {
        let v = _mm256_loadu_ps(s.as_ptr().add(i));
        nan = _mm256_or_ps(nan, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
        vmx = _mm256_max_ps(vmx, v);
        vmn = _mm256_min_ps(vmn, v);
        i += 8;
    }
    if _mm256_movemask_ps(nan) != 0 {
        return None;
    }
    let mut a = [0.0f32; 8];
    let mut b = [0.0f32; 8];
    _mm256_storeu_ps(a.as_mut_ptr(), vmx);
    _mm256_storeu_ps(b.as_mut_ptr(), vmn);
    let (mut mx, mut mn) = (0.0f32, 0.0f32);
    for k in 0..8 {
        mx = if mx > a[k] { mx } else { a[k] };
        mn = if mn < b[k] { mn } else { b[k] };
    }
    for &v in &s[n8..] {
        if v.is_nan() {
            return None;
        }
        mx = if mx > v { mx } else { v };
        mn = if mn < v { mn } else { v };
    }
    Some(if mx > -mn { mx } else { -mn })
}

/// `floorf(x) as i32` (saturating, NaN -> 0) without the libm call: the
/// baseline x86-64 target has no `roundss`, so `f32::floor` is a function call.
#[inline(always)]
pub fn floor_i32(x: f32) -> i32 {
    let t = x as i32;
    // no branch: whether the truncation went up is data (the PVQ projection calls this per sample)
    t.saturating_sub(((t as f32) > x) as i32)
}

/// `MAX32` for floats: `b` wins when `a > b` is false (so NaN in `a` yields `b`), as in libopus.
#[inline]
pub fn max32(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// `MIN32` for floats: `b` wins when `a < b` is false (so NaN in `a` yields `b`), as in libopus.
#[inline]
pub fn min32(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

#[cfg(test)]
mod simd_tests {
    use super::*;

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
    }

    #[test]
    fn lrint_matches_round_ties_even() {
        let specials = [
            0.5f32,
            1.5,
            2.5,
            -0.5,
            -1.5,
            -2.5,
            0.49999997,
            1e10,
            -1e10,
            2147483520.0,
            -2147483648.0,
            2147483648.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            8388609.0,
        ];
        let mut seed = 1u32;
        let vals =
            specials.iter().copied().chain((0..100_000).map(|i| lcg(&mut seed) * [4.0f32, 1e3, 1e7, 1e9][i % 4]));
        for x in vals {
            let r = x.round_ties_even();
            let want = if (-2147483648.0..2147483648.0).contains(&r) { r as i32 } else { i32::MIN };
            assert_eq!(lrint(x), want, "lrint({x})");
            assert_eq!(round_even_sat(x), x.round_ties_even() as i32, "round_even_sat({x})");
        }
    }

    /// Same value as the scalar loop (up to the sign of a zero result), NaN where it gives NaN.
    #[test]
    fn maxabs_seq_matches_scalar() {
        let mut seed = 3u32;
        for len in [0usize, 1, 7, 15, 16, 17, 33, 960, 1919, 1920] {
            for trial in 0..200 {
                let mut v: Vec<f32> = (0..len).map(|_| lcg(&mut seed) * 70000.0).collect();
                if len > 0 {
                    match trial % 6 {
                        0 => v[trial % len] = f32::NAN,
                        1 => v[len - 1] = f32::NAN,
                        2 => v[(trial * 7) % len] = f32::INFINITY,
                        3 => v.iter_mut().for_each(|x| *x = if *x < 0.0 { -0.0 } else { 0.0 }),
                        _ => {}
                    }
                }
                let (a, b) = (maxabs_seq(&v), maxabs_scalar(&v));
                assert!(a == b || (a.is_nan() && b.is_nan()), "len {len} trial {trial}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn sumsq_not_below_matches_serial() {
        let mut seed = 5u32;
        for len in [1usize, 15, 16, 240, 1920] {
            for trial in 0..400 {
                // amplitudes that put the sum of squares around 1e9
                let amp = (1e9f32 / len as f32).sqrt() * [0.5f32, 0.995, 1.0, 1.005, 1.2, 3.46][trial % 6];
                let mut v: Vec<f32> = (0..len).map(|_| lcg(&mut seed) * amp * 3.46).collect();
                if trial % 50 == 7 {
                    v[trial % len] = f32::NAN;
                }
                if trial % 50 == 8 {
                    v[trial % len] = 3e38;
                }
                let sum = inner_prod(&v, &v);
                assert_eq!(sumsq_not_below(&v, 1e9), !(sum < 1e9f32) || sum.is_nan(), "len {len} trial {trial}");
            }
        }
    }
}
