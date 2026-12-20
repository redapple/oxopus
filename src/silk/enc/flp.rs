//! Float helpers of the SILK encoder (`silk/float/*.c`, `SigProc_FLP.h`), in
//! the plain-C operation order: products of floats are summed in double four
//! at a time where libopus does so.

/// `silk_inner_product_FLP_c`.
pub(crate) fn inner_product(a: &[f32], b: &[f32], n: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if crate::arch::stock_x86::active() {
        return crate::arch::stock_x86::silk_inner_product(a, b, n);
    }
    let (a, b) = (&a[..n], &b[..n]);
    if crate::arch::stock_x86::arm_fma() {
        return dot4_fma(a, b);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() {
        // SAFETY: AVX2 detected; the slices have the same length.
        return unsafe { inner_product_avx2(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; the slices have the same length.
    return unsafe { inner_product_neon(a, b) };
    #[cfg(not(target_arch = "aarch64"))]
    inner_product_scalar(a, b)
}

/// The plain-C loop of `silk_inner_product_FLP_c`: each group of four is summed in the C order
/// `((p0 + p1) + p2) + p3` (products exact in f64), then added to `r`.
#[cfg(any(not(target_arch = "aarch64"), test))]
fn inner_product_scalar(a: &[f32], b: &[f32]) -> f64 {
    inner_product_from(a, b, 0, 0.0)
}

/// [`inner_product_scalar`] continued from element `i` (a multiple of 4) with the sum `r` so far.
fn inner_product_from(a: &[f32], b: &[f32], mut i: usize, mut r: f64) -> f64 {
    let n = a.len().min(b.len());
    while i + 3 < n {
        r += a[i] as f64 * b[i] as f64
            + a[i + 1] as f64 * b[i + 1] as f64
            + a[i + 2] as f64 * b[i + 2] as f64
            + a[i + 3] as f64 * b[i + 3] as f64;
        i += 4;
    }
    while i < n {
        r += a[i] as f64 * b[i] as f64;
        i += 1;
    }
    r
}

/// [`inner_product_scalar`] in NEON, eight elements (two groups of four) per step: the products
/// are exact in f64, two groups are transposed so that each lane sums one group in the C order
/// `((p0 + p1) + p2) + p3`, and the two group sums are then added to `r` one after the other, so
/// the bits are unchanged (no fused multiply-add, no reassociation).
#[cfg(target_arch = "aarch64")]
unsafe fn inner_product_neon(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut r = 0.0f64;
    let mut i = 0;
    // (p0, p1) and (p2, p3) of one group of four
    let prod = |k: usize| {
        let x = vld1q_f32(pa.add(k));
        let y = vld1q_f32(pb.add(k));
        (
            vmulq_f64(vcvt_f64_f32(vget_low_f32(x)), vcvt_f64_f32(vget_low_f32(y))),
            vmulq_f64(vcvt_high_f64_f32(x), vcvt_high_f64_f32(y)),
        )
    };
    while i + 8 <= n {
        let ((lo0, hi0), (lo1, hi1)) = (prod(i), prod(i + 4));
        let s = vaddq_f64(
            vaddq_f64(vaddq_f64(vzip1q_f64(lo0, lo1), vzip2q_f64(lo0, lo1)), vzip1q_f64(hi0, hi1)),
            vzip2q_f64(hi0, hi1),
        );
        r += vgetq_lane_f64::<0>(s);
        r += vgetq_lane_f64::<1>(s);
        i += 8;
    }
    inner_product_from(a, b, i, r)
}

/// [`inner_product`], four groups of four per step: the sixteen products (exact in f64) are
/// transposed so that each lane sums one group in the C order, and the group sums are then added
/// to `r` one after the other, so the bits are unchanged.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn inner_product_avx2(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut r = 0.0f64;
    let mut i = 0;
    while i + 16 <= n {
        let p: [__m256d; 4] = std::array::from_fn(|g| {
            let x = _mm256_cvtps_pd(_mm_loadu_ps(pa.add(i + 4 * g)));
            let y = _mm256_cvtps_pd(_mm_loadu_ps(pb.add(i + 4 * g)));
            _mm256_mul_pd(x, y)
        });
        let (t0, t1) = (_mm256_unpacklo_pd(p[0], p[1]), _mm256_unpackhi_pd(p[0], p[1]));
        let (t2, t3) = (_mm256_unpacklo_pd(p[2], p[3]), _mm256_unpackhi_pd(p[2], p[3]));
        let c0 = _mm256_permute2f128_pd::<0x20>(t0, t2);
        let c1 = _mm256_permute2f128_pd::<0x20>(t1, t3);
        let c2 = _mm256_permute2f128_pd::<0x31>(t0, t2);
        let c3 = _mm256_permute2f128_pd::<0x31>(t1, t3);
        let mut g = [0f64; 4];
        _mm256_storeu_pd(g.as_mut_ptr(), _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(c0, c1), c2), c3));
        for v in g {
            r += v;
        }
        i += 16;
    }
    while i + 3 < n {
        r += a[i] as f64 * b[i] as f64
            + a[i + 1] as f64 * b[i + 1] as f64
            + a[i + 2] as f64 * b[i + 2] as f64
            + a[i + 3] as f64 * b[i + 3] as f64;
        i += 4;
    }
    while i < n {
        r += a[i] as f64 * b[i] as f64;
        i += 1;
    }
    r
}

/// `silk_inner_product_FLP` / `silk_energy_FLP` as clang builds them for arm64 (stock arm64
/// mode): each group of four `a*b + c*d + e*f + g*h` (in double) is the fused chain
/// `fma(g, h, fma(e, f, fma(a, b, c*d)))`, added to the sum unfused; the tail is fused.
fn dot4_fma(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let d = |k: usize| (a[k] as f64, b[k] as f64);
    let mut r = 0.0f64;
    let mut i = 0;
    while i + 3 < n {
        let ((a0, b0), (a1, b1), (a2, b2), (a3, b3)) = (d(i), d(i + 1), d(i + 2), d(i + 3));
        r += a3.mul_add(b3, a2.mul_add(b2, a0.mul_add(b0, a1 * b1)));
        i += 4;
    }
    while i < n {
        let (x, y) = d(i);
        r = x.mul_add(y, r);
        i += 1;
    }
    r
}

/// `silk_energy_FLP`.
pub(crate) fn energy(a: &[f32], n: usize) -> f64 {
    let a = &a[..n];
    if crate::arch::stock_x86::arm_fma() {
        return dot4_fma(a, a);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64. `a[i] * a[i]` is `inner_product(a, a)` term for term.
    return unsafe { inner_product_neon(a, a) };
    #[cfg(not(target_arch = "aarch64"))]
    inner_product_scalar(a, a)
}

/// `silk_autocorrelation_FLP`.
pub(crate) fn autocorrelation(out: &mut [f32], x: &[f32], n: usize, count: usize) {
    let count = count.min(n);
    for i in 0..count {
        out[i] = inner_product(x, &x[i..], n - i) as f32;
    }
}

/// `silk_schur_FLP`: reflection coefficients, returns the residual energy.
pub(crate) fn schur(refl: &mut [f32], ac: &[f32], order: usize) -> f32 {
    let fma = crate::arch::stock_x86::arm_fma();
    let mut c = [[0f64; 2]; 25];
    for k in 0..=order {
        c[k] = [ac[k] as f64; 2];
    }
    for k in 0..order {
        // silk_max_float is a macro: compared in double, 1e-9f widened
        let d = if c[0][1] > 1e-9f32 as f64 { c[0][1] } else { 1e-9f32 as f64 };
        let rc = -c[k + 1][0] / d;
        refl[k] = rc as f32;
        for n in 0..order - k {
            let t1 = c[n + k + 1][0];
            let t2 = c[n][1];
            c[n + k + 1][0] = madd64(t2, rc, t1, fma);
            c[n][1] = madd64(t1, rc, t2, fma);
        }
    }
    c[0][1] as f32
}

/// `silk_k2a_FLP`.
pub(crate) fn k2a(a: &mut [f32], rc: &[f32], order: usize) {
    let fma = crate::arch::stock_x86::arm_fma();
    for k in 0..order {
        let rck = rc[k];
        for n in 0..(k + 1) >> 1 {
            let t1 = a[n];
            let t2 = a[k - n - 1];
            a[n] = crate::arch::mathops::madd(t2, rck, t1, fma);
            a[k - n - 1] = crate::arch::mathops::madd(t1, rck, t2, fma);
        }
        a[k] = -rck;
    }
}

/// `silk_bwexpander_FLP`.
pub(crate) fn bwexpander(ar: &mut [f32], d: usize, chirp: f32) {
    let mut cfac = chirp;
    for v in &mut ar[..d - 1] {
        *v *= cfac;
        cfac *= chirp;
    }
    ar[d - 1] *= cfac;
}

/// `a * b + c` in double, fused when `fma` (stock arm64 mode).
#[inline(always)]
pub(crate) fn madd64(a: f64, b: f64, c: f64, fma: bool) -> f64 {
    if fma {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `PI` of SigProc_FLP.h.
pub(crate) const PI: f32 = 3.1415926536;

/// `silk_apply_sine_window_FLP` (win_type 1: rising, 2: falling).
pub(crate) fn apply_sine_window(out: &mut [f32], x: &[f32], win_type: i32, length: usize) {
    if crate::arch::stock_x86::arm_fma() {
        apply_sine_window_f::<true>(out, x, win_type, length)
    } else {
        apply_sine_window_f::<false>(out, x, win_type, length)
    }
}

/// `apply_sine_window` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
fn apply_sine_window_f<const F: bool>(out: &mut [f32], x: &[f32], win_type: i32, length: usize) {
    let freq = PI / (length as f32 + 1.0);
    let c = 2.0f32 - freq * freq;
    let (mut s0, mut s1) = if win_type < 2 { (0.0f32, freq) } else { (1.0f32, 0.5f32 * c) };
    // stock arm64: `c * S - S'` fused (clang)
    let fma = F;
    let mut k = 0;
    while k < length {
        out[k] = x[k] * 0.5f32 * (s0 + s1);
        out[k + 1] = x[k + 1] * s1;
        s0 = crate::arch::mathops::madd(c, s1, -s0, fma);
        out[k + 2] = x[k + 2] * 0.5f32 * (s1 + s0);
        out[k + 3] = x[k + 3] * s0;
        s1 = crate::arch::mathops::madd(c, s0, -s1, fma);
        k += 4;
    }
}

/// `silk_LPC_analysis_filter_FLP` (orders 6, 8, 10, 12, 16): r[ix] =
/// s[ix] - sum_j s[ix-1-j] * a[j], summed left to right in float; the first
/// `order` outputs are zero.
pub(crate) fn lpc_analysis_filter(r: &mut [f32], a: &[f32], s: &[f32], length: usize, order: usize) {
    if crate::arch::stock_x86::arm_fma() {
        // clang (arm64): the unrolled `s[-1]*a0 + s[-2]*a1 + ...` is fma(..., fma(s[-3], a2, fma(s[-1], a0, s[-2]*a1)))
        #[allow(unused_mut)]
        let mut start = order;
        #[cfg(target_arch = "aarch64")]
        if length > order && order >= 2 {
            start = lpc_analysis_filter_neon::<true>(r, a, s, length, order);
        }
        for ix in start..length {
            let mut pred = s[ix - 1].mul_add(a[0], s[ix - 2] * a[1]);
            for j in 2..order {
                pred = s[ix - 1 - j].mul_add(a[j], pred);
            }
            r[ix] = s[ix] - pred;
        }
        for v in &mut r[..order] {
            *v = 0.0;
        }
        return;
    }
    #[allow(unused_mut)]
    let mut start = order;
    #[cfg(target_arch = "x86_64")]
    if length > order && crate::arch::cpu::avx2() {
        // SAFETY: AVX2 detected; the kernel checks the slice lengths and only reads
        // s[ix - order .. ix + 8] with ix + 8 <= length.
        start = unsafe { crate::celt::mdct::avx2::lpc_analysis_filter(r, a, s, length, order) };
    }
    #[cfg(target_arch = "aarch64")]
    if length > order && crate::arch::cpu::neon() {
        start = lpc_analysis_filter_neon::<false>(r, a, s, length, order);
    }
    for ix in start..length {
        let mut pred = s[ix - 1] * a[0];
        for j in 1..order {
            pred += s[ix - 1 - j] * a[j];
        }
        r[ix] = s[ix] - pred;
    }
    for v in &mut r[..order] {
        *v = 0.0;
    }
}

/// The outputs `ix .. ix + 8` in two NEON vectors, each lane summing its taps in the scalar order
/// (unfused mul then add); returns where the scalar loop takes over.
#[cfg(target_arch = "aarch64")]
fn lpc_analysis_filter_neon<const F: bool>(r: &mut [f32], a: &[f32], s: &[f32], length: usize, order: usize) -> usize {
    use core::arch::aarch64::*;
    assert!(order >= 1 + F as usize && a.len() >= order && s.len() >= length && r.len() >= length);
    let mut ix = order;
    // SAFETY: NEON is baseline; reads s[ix - order .. ix + 8] and writes r[ix .. ix + 8] with
    // ix >= order and ix + 8 <= length (asserted lengths).
    unsafe {
        while ix + 8 <= length {
            let p = s.as_ptr().add(ix - 1);
            let a0 = vdupq_n_f32(a[0]);
            let (mut lo, mut hi);
            if F {
                // stock arm64: fma(s[-1], a0, s[-2]*a1), then fma(s[-1-j], a[j], .) per lane
                let a1 = vdupq_n_f32(a[1]);
                lo = vfmaq_f32(vmulq_f32(vld1q_f32(p.sub(1)), a1), vld1q_f32(p), a0);
                hi = vfmaq_f32(vmulq_f32(vld1q_f32(p.sub(1).add(4)), a1), vld1q_f32(p.add(4)), a0);
                for j in 2..order {
                    let c = vdupq_n_f32(*a.get_unchecked(j));
                    lo = vfmaq_f32(lo, vld1q_f32(p.sub(j)), c);
                    hi = vfmaq_f32(hi, vld1q_f32(p.sub(j).add(4)), c);
                }
            } else {
                lo = vmulq_f32(vld1q_f32(p), a0);
                hi = vmulq_f32(vld1q_f32(p.add(4)), a0);
                for j in 1..order {
                    let c = vdupq_n_f32(*a.get_unchecked(j));
                    lo = vaddq_f32(lo, vmulq_f32(vld1q_f32(p.sub(j)), c));
                    hi = vaddq_f32(hi, vmulq_f32(vld1q_f32(p.sub(j).add(4)), c));
                }
            }
            let cur = s.as_ptr().add(ix);
            vst1q_f32(r.as_mut_ptr().add(ix), vsubq_f32(vld1q_f32(cur), lo));
            vst1q_f32(r.as_mut_ptr().add(ix + 4), vsubq_f32(vld1q_f32(cur.add(4)), hi));
            ix += 8;
        }
    }
    ix
}

/// `silk_insertion_sort_decreasing_FLP`: the K largest of a[..L] in
/// decreasing order in a[..K], their original indices in idx.
pub(crate) fn insertion_sort_decreasing(a: &mut [f32], idx: &mut [i32], l: usize, k: usize) {
    for (i, v) in idx[..k].iter_mut().enumerate() {
        *v = i as i32;
    }
    for i in 1..k {
        let value = a[i];
        let mut j = i as isize - 1;
        while j >= 0 && value > a[j as usize] {
            a[j as usize + 1] = a[j as usize];
            idx[j as usize + 1] = idx[j as usize];
            j -= 1;
        }
        a[(j + 1) as usize] = value;
        idx[(j + 1) as usize] = i as i32;
    }
    for i in k..l {
        let value = a[i];
        if value > a[k - 1] {
            let mut j = k as isize - 2;
            while j >= 0 && value > a[j as usize] {
                a[j as usize + 1] = a[j as usize];
                idx[j as usize + 1] = idx[j as usize];
                j -= 1;
            }
            a[(j + 1) as usize] = value;
            idx[(j + 1) as usize] = i as i32;
        }
    }
}

/// `silk_log2` (float of a double expression).
pub(crate) fn log2(x: f64) -> f32 {
    (3.32192809488736 * x.log10()) as f32
}

/// `float2int` on x86-64 (`cvtss2si`: nearest, ties to even; out of range
/// gives i32::MIN).
#[inline]
pub(crate) fn float2int(x: f32) -> i32 {
    crate::arch::mathops::lrint(x)
}

/// `silk_float2short_array`.
pub(crate) fn float2short(out: &mut [i16], x: &[f32]) {
    for (o, &v) in out.iter_mut().zip(x) {
        *o = float2int(v).clamp(-32768, 32767) as i16;
    }
}

#[cfg(test)]
mod simd_tests {
    /// The AVX2 / NEON `lpc_analysis_filter` against the scalar loop, for the SILK orders and
    /// lengths around the 8-output blocks.
    #[test]
    fn lpc_analysis_filter_matches_scalar() {
        let mut seed = 7u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for order in [6usize, 8, 10, 12, 16] {
            for length in [order, order + 1, order + 7, order + 8, order + 9, 80, 101, 160, 324] {
                let s: Vec<f32> = (0..length).map(|_| rnd() * 3e4).collect();
                let a: Vec<f32> = (0..order).map(|_| rnd() * 2.0).collect();
                let mut got = vec![7f32; length];
                super::lpc_analysis_filter(&mut got, &a, &s, length, order);
                let mut want = vec![0f32; length];
                for ix in order..length {
                    let mut pred = s[ix - 1] * a[0];
                    for j in 1..order {
                        pred += s[ix - 1 - j] * a[j];
                    }
                    want[ix] = s[ix] - pred;
                }
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "order {order} length {length}"
                );
                // stock arm64's fused kernel against the fused scalar chain
                #[cfg(target_arch = "aarch64")]
                if length > order {
                    let mut got = vec![7f32; length];
                    let start = super::lpc_analysis_filter_neon::<true>(&mut got, &a, &s, length, order);
                    for ix in order..start {
                        let mut pred = s[ix - 1].mul_add(a[0], s[ix - 2] * a[1]);
                        for j in 2..order {
                            pred = s[ix - 1 - j].mul_add(a[j], pred);
                        }
                        assert_eq!(
                            got[ix].to_bits(),
                            (s[ix] - pred).to_bits(),
                            "fma order {order} length {length} ix {ix}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    /// The AVX2 kernel keeps the C summation order: same bits as the plain loop, all tail lengths.
    #[test]
    fn inner_product_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 7u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            // Widely spread magnitudes, so that a different summation order shows.
            ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * (1u32 << (seed & 23)) as f32
        };
        let a: Vec<f32> = (0..700).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..700).map(|_| rnd()).collect();
        for n in (0..80).chain([319, 320, 697]) {
            let mut want = 0.0f64;
            let mut i = 0;
            while i + 3 < n {
                let p = |k: usize| a[i + k] as f64 * b[i + k] as f64;
                want += p(0) + p(1) + p(2) + p(3);
                i += 4;
            }
            for k in i..n {
                want += a[k] as f64 * b[k] as f64;
            }
            // SAFETY: AVX2 detected above.
            let got = unsafe { super::inner_product_avx2(&a[..n], &b[..n]) };
            assert_eq!(got.to_bits(), want.to_bits(), "n {n}");
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests_neon {
    /// The NEON kernel keeps the C summation order: same bits as the plain loop, all tail lengths,
    /// for `inner_product` and for `energy`.
    #[test]
    fn inner_product_neon_matches_scalar() {
        let mut seed = 7u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            // Widely spread magnitudes, so that a different summation order shows.
            ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * (1u32 << (seed & 23)) as f32
        };
        let a: Vec<f32> = (0..700).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..700).map(|_| rnd()).collect();
        for n in (0..80).chain([319, 320, 697]) {
            let want = super::inner_product_scalar(&a[..n], &b[..n]);
            // SAFETY: NEON is baseline on aarch64.
            let got = unsafe { super::inner_product_neon(&a[..n], &b[..n]) };
            assert_eq!(got.to_bits(), want.to_bits(), "inner_product n {n}");
            if !crate::arch::stock_x86::arm_fma() {
                assert_eq!(super::energy(&a, n).to_bits(), super::inner_product_scalar(&a[..n], &a[..n]).to_bits(), "energy n {n}");
            }
        }
    }
}
