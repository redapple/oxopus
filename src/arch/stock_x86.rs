//! The float kernels a stock x86-64 libopus build (CMake defaults: SSE
//! presumed, AVX2/FMA by run-time detection) uses in the encoder, ported
//! instruction for instruction, for the encoder's "stock x86" mode
//! (`OpusEncoder::set_stock_x86_kernels`). They change the summation order of
//! plain C (four-lane sums, FMA) and the PVQ search uses `rcpps`/`rsqrtps`, so
//! in this mode the packets match stock libopus on an AVX2+FMA CPU, not
//! plain-C libopus. Sources (libopus 1.6.1): `celt/x86/pitch_sse.c`
//! (`celt_inner_prod_sse`, `dual_inner_prod_sse`, `comb_filter_const_sse`),
//! `celt/x86/pitch_avx.c` (`celt_pitch_xcorr_avx2`), `celt/x86/vq_sse2.c`
//! (`op_pvq_search_sse2`), `silk/float/x86/inner_product_FLP_avx2.c`.
//!
//! Which kernel runs is chosen per thread by [`KernelMode`], which the encoder
//! sets for the duration of one `encode_float` call ([`ModeGuard`]); the decoder
//! never sets it.

use std::cell::Cell;

/// Which float kernels the encoder runs. One value per `OpusEncoder`, installed in a
/// thread-local for the duration of an encode call ([`ModeGuard`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum KernelMode {
    /// Plain-C libopus order: bit-exact with `-DOPUS_DISABLE_INTRINSICS=ON`.
    #[default]
    Exact,
    /// The kernels of a stock x86-64 libopus (`OpusEncoder::set_stock_x86_kernels`).
    Stock,
    /// Experimental fast mode (`OpusEncoder::set_fast`): the stock kernels on x86, NEON FMA sums
    /// on aarch64, plus FMA / blocked scans on the serial recurrences. Matches no libopus build.
    Fast,
    /// Decoder fast mode on aarch64 (`OpusDecoder::set_fast`): the fused (FMA) float paths, not
    /// bit-exact with plain-C libopus. Never set by the encoder.
    #[allow(dead_code)]
    DecFast,
}

thread_local! {
    static MODE: Cell<KernelMode> = const { Cell::new(KernelMode::Exact) };
}

/// Whether the current thread is inside a decode call in the aarch64 decoder fast mode.
#[inline(always)]
#[cfg(target_arch = "aarch64")]
pub fn dec_fast() -> bool {
    MODE.with(|m| m.get()) == KernelMode::DecFast
}

/// Whether the current thread is inside an encode call in the experimental fast mode
/// (`OpusEncoder::set_fast`): stock kernels plus FMA / blocked scans on the serial
/// recurrences. Not bit-exact with any libopus build.
#[inline(always)]
pub fn fast() -> bool {
    MODE.with(|m| m.get()) == KernelMode::Fast
}

/// Whether the scalar and NEON code runs its fused (clang-style FMA) variants: stock arm64 mode
/// (`arm_fma`), or the experimental fast mode on aarch64 (not bit-exact there: the kernels of
/// `arch::fast` reassociate their sums on top). `arm_fma` alone stays false in fast mode, because
/// `arch::fast` uses it to pick the stock lane-for-lane kernels over the reassociated ones.
#[inline(always)]
pub fn fused() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        matches!(MODE.with(|m| m.get()), KernelMode::Stock | KernelMode::DecFast | KernelMode::Fast)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Fast or stock mode (one read of the mode).
#[inline(always)]
#[cfg(target_arch = "aarch64")]
pub fn not_exact() -> bool {
    MODE.with(|m| m.get()) != KernelMode::Exact
}

/// Whether the current thread is inside an encode call that runs the stock x86 kernels
/// (stock mode, or fast mode which builds on them).
#[inline(always)]
#[cfg(target_arch = "x86_64")]
pub fn active() -> bool {
    MODE.with(|m| m.get()) != KernelMode::Exact
}

/// Sets the kernel mode for the current thread until dropped (restores the previous one).
pub(crate) struct ModeGuard(KernelMode);

impl ModeGuard {
    pub(crate) fn new(mode: KernelMode) -> Self {
        ModeGuard(MODE.with(|m| m.replace(mode)))
    }
}

impl Drop for ModeGuard {
    fn drop(&mut self) {
        MODE.with(|m| m.set(self.0));
    }
}

/// Whether stock mode can run here: on x86-64 a CPU with the AVX2+FMA dispatch of stock libopus;
/// on aarch64 always (stock arm64 mode: FMA and NEON are baseline).
pub fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// Whether the current thread is inside an encode call in **stock arm64** mode: libopus as
/// clang builds it for arm64 by default (`-ffp-contract=on`), where every `a * b + c` written
/// within one C expression is one fused multiply-add. Call sites mirror those expressions with
/// [`crate::arch::mathops::madd`]; read this once per function, not per sample.
#[inline(always)]
pub fn arm_fma() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        matches!(MODE.with(|m| m.get()), KernelMode::Stock | KernelMode::DecFast)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Whether the experimental encoder fast mode can run here: AVX2+FMA on x86-64,
/// NEON (baseline, unless `OXOPUS_NO_SIMD` is set) on aarch64.
pub fn fast_supported() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        crate::arch::cpu::neon()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        supported()
    }
}

#[cfg(target_arch = "x86_64")]
pub use imp::*;

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::*;

    /// `celt_inner_prod_sse`.
    pub fn inner_prod(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        // SAFETY: SSE is baseline on x86-64; loads stay below n.
        unsafe {
            let mut sum = _mm_setzero_ps();
            let mut i = 0;
            while i + 3 < n {
                let xi = _mm_loadu_ps(x.as_ptr().add(i));
                let yi = _mm_loadu_ps(y.as_ptr().add(i));
                sum = _mm_add_ps(sum, _mm_mul_ps(xi, yi));
                i += 4;
            }
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_shuffle_ps::<0x55>(sum, sum));
            let mut xy = _mm_cvtss_f32(sum);
            while i < n {
                xy += x[i] * y[i];
                i += 1;
            }
            xy
        }
    }

    /// `dual_inner_prod_sse`: `(sum x*y01, sum x*y02)` over `x.len()`.
    pub fn dual_inner_prod(x: &[f32], y01: &[f32], y02: &[f32]) -> (f32, f32) {
        let n = x.len();
        assert!(y01.len() >= n && y02.len() >= n);
        // SAFETY: SSE baseline; loads stay below n.
        unsafe {
            let mut s1 = _mm_setzero_ps();
            let mut s2 = _mm_setzero_ps();
            let mut i = 0;
            while i + 3 < n {
                let xi = _mm_loadu_ps(x.as_ptr().add(i));
                s1 = _mm_add_ps(s1, _mm_mul_ps(xi, _mm_loadu_ps(y01.as_ptr().add(i))));
                s2 = _mm_add_ps(s2, _mm_mul_ps(xi, _mm_loadu_ps(y02.as_ptr().add(i))));
                i += 4;
            }
            s1 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
            s1 = _mm_add_ss(s1, _mm_shuffle_ps::<0x55>(s1, s1));
            s2 = _mm_add_ps(s2, _mm_movehl_ps(s2, s2));
            s2 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
            let (mut a, mut b) = (_mm_cvtss_f32(s1), _mm_cvtss_f32(s2));
            while i < n {
                a += x[i] * y01[i];
                b += x[i] * y02[i];
                i += 1;
            }
            (a, b)
        }
    }

    /// `celt_pitch_xcorr_avx2`: `xcorr[i] = sum_j x[j] * y[i + j]`, `j < len`.
    pub fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
        assert!(x.len() >= len && xcorr.len() >= max_pitch);
        assert!(max_pitch == 0 || y.len() >= max_pitch - 1 + len);
        let mut i = 0;
        while i + 7 < max_pitch {
            // The kernel reads y[i .. i + 7 + len] (masked past len) and x[..len].
            // SAFETY: AVX2+FMA checked by `supported()` before the mode can be enabled; masked
            // loads never touch elements past len.
            unsafe { xcorr_kernel_avx(x, &y[i..], &mut xcorr[i..i + 8], len) };
            i += 8;
        }
        while i < max_pitch {
            xcorr[i] = inner_prod(&x[..len], &y[i..i + len]);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn xcorr_kernel_avx(x: &[f32], y: &[f32], sum: &mut [f32], len: usize) {
        let mut xs = [_mm256_setzero_ps(); 8];
        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let mut i = 0usize;
        while i + 7 < len {
            let x0 = _mm256_loadu_ps(xp.add(i));
            for (k, s) in xs.iter_mut().enumerate() {
                *s = _mm256_fmadd_ps(x0, _mm256_loadu_ps(yp.add(i + k)), *s);
            }
            i += 8;
        }
        if i != len {
            const MASK: [i32; 15] = [-1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
            let m = _mm256_loadu_si256(MASK.as_ptr().add(7 + i - len) as *const __m256i);
            let x0 = _mm256_maskload_ps(xp.add(i), m);
            for (k, s) in xs.iter_mut().enumerate() {
                *s = _mm256_fmadd_ps(x0, _mm256_maskload_ps(yp.add(i + k), m), *s);
            }
        }
        let p = |a: __m256, b: __m256| {
            _mm256_add_ps(_mm256_permute2f128_ps::<0x20>(a, b), _mm256_permute2f128_ps::<0x31>(a, b))
        };
        let s0 = p(xs[0], xs[4]);
        let s1 = p(xs[1], xs[5]);
        let s2 = p(xs[2], xs[6]);
        let s3 = p(xs[3], xs[7]);
        let h0 = _mm256_hadd_ps(s0, s1);
        let h1 = _mm256_hadd_ps(s2, s3);
        _mm256_storeu_ps(sum.as_mut_ptr(), _mm256_hadd_ps(h0, h1));
    }

    /// `comb_filter_const_sse`: `y[i] = x[i] + g10*x[i-T] + (g11*(x[i-T+1]+x[i-T-1]) +
    /// g12*(x[i-T+2]+x[i-T-2]))` for `i < n` (multiples of 4; `x[xoff]` is sample 0).
    pub fn comb_filter_const(y: &mut [f32], x: &[f32], xoff: usize, t: usize, n: usize, g10: f32, g11: f32, g12: f32) {
        assert!(xoff >= t + 2 && x.len() >= xoff + n && y.len() >= n);
        let n4 = n & !3;
        for i in 0..n4 {
            let b = xoff + i - t;
            let v = x[xoff + i] + g10 * x[b];
            let v2 = g11 * (x[b + 1] + x[b - 1]) + g12 * (x[b + 2] + x[b - 2]);
            y[i] = v + v2;
        }
        // stock libopus leaves y[n4..n] untouched (its tail loop is CUSTOM_MODES only);
        // CELT never calls it with such an n
        debug_assert_eq!(n4, n);
    }

    /// `op_pvq_search_sse2`. `x` is the band (length n, not modified), `iy` gets the
    /// signed pulses; returns `yy`.
    /// Scratch of [`op_pvq_search`], kept by the caller so it is not cleared per call:
    /// every entry the search reads is written first.
    pub struct PvqScratch {
        xb: [f32; 180],
        y: [f32; 180],
        ib: [i32; 180],
        signy: [f32; 180],
    }

    impl PvqScratch {
        pub fn new() -> Self {
            PvqScratch { xb: [0.0; 180], y: [0.0; 180], ib: [0; 180], signy: [0.0; 180] }
        }
    }

    impl Default for PvqScratch {
        fn default() -> Self {
            Self::new()
        }
    }

    pub fn op_pvq_search(x: &[f32], iy: &mut [i32], k: i32, sc: &mut PvqScratch) -> f32 {
        let n = x.len();
        assert!(iy.len() >= n && n <= 176);
        let PvqScratch { xb, y, ib, signy } = sc;
        xb[..n].copy_from_slice(x);
        // libopus: X[N] = X[N+1] = X[N+2] = 0 (read by the first vector loop)
        xb[n..n + 3].fill(0.0);
        let n4 = (n + 3) & !3;
        // SAFETY: SSE/SSE2 baseline; every access is inside the 180-element buffers (n4 + 3 <= 179).
        unsafe {
            let signmask = _mm_set_ps1(-0.0);
            let fours = _mm_set_epi32(4, 4, 4, 4);
            let mut sums = _mm_setzero_ps();
            let mut j = 0;
            while j < n {
                let x4 = _mm_loadu_ps(xb.as_ptr().add(j));
                let s4 = _mm_cmplt_ps(x4, _mm_setzero_ps());
                let x4 = _mm_andnot_ps(signmask, x4);
                sums = _mm_add_ps(sums, x4);
                _mm_storeu_ps(y.as_mut_ptr().add(j), _mm_setzero_ps());
                _mm_storeu_si128(ib.as_mut_ptr().add(j) as *mut __m128i, _mm_setzero_si128());
                _mm_storeu_ps(xb.as_mut_ptr().add(j), x4);
                _mm_storeu_ps(signy.as_mut_ptr().add(j), s4);
                j += 4;
            }
            sums = _mm_add_ps(sums, _mm_shuffle_ps::<0b01_00_11_10>(sums, sums));
            sums = _mm_add_ps(sums, _mm_shuffle_ps::<0b10_11_00_01>(sums, sums));
            let (mut xy, mut yy) = (0.0f32, 0.0f32);
            let mut pulses_left = k;
            if k > (n >> 1) as i32 {
                let sum = _mm_cvtss_f32(sums);
                if !(sum > 1e-15f32 && sum < 64.0) {
                    xb[0] = 1.0;
                    for v in &mut xb[1..n] {
                        *v = 0.0;
                    }
                    sums = _mm_set_ps1(1.0);
                }
                let rcp4 = _mm_mul_ps(_mm_set_ps1((k as f64 + 0.8) as f32), _mm_rcp_ps(sums));
                let mut xy4 = _mm_setzero_ps();
                let mut yy4 = _mm_setzero_ps();
                let mut psum = _mm_setzero_si128();
                let mut j = 0;
                while j < n {
                    let x4 = _mm_loadu_ps(xb.as_ptr().add(j));
                    let rx4 = _mm_mul_ps(x4, rcp4);
                    let iy4 = _mm_cvttps_epi32(rx4);
                    psum = _mm_add_epi32(psum, iy4);
                    _mm_storeu_si128(ib.as_mut_ptr().add(j) as *mut __m128i, iy4);
                    let y4 = _mm_cvtepi32_ps(iy4);
                    xy4 = _mm_add_ps(xy4, _mm_mul_ps(x4, y4));
                    yy4 = _mm_add_ps(yy4, _mm_mul_ps(y4, y4));
                    _mm_storeu_ps(y.as_mut_ptr().add(j), _mm_add_ps(y4, y4));
                    j += 4;
                }
                psum = _mm_add_epi32(psum, _mm_shuffle_epi32::<0b01_00_11_10>(psum));
                psum = _mm_add_epi32(psum, _mm_shuffle_epi32::<0b10_11_00_01>(psum));
                pulses_left -= _mm_cvtsi128_si32(psum);
                xy4 = _mm_add_ps(xy4, _mm_shuffle_ps::<0b01_00_11_10>(xy4, xy4));
                xy4 = _mm_add_ps(xy4, _mm_shuffle_ps::<0b10_11_00_01>(xy4, xy4));
                xy = _mm_cvtss_f32(xy4);
                yy4 = _mm_add_ps(yy4, _mm_shuffle_ps::<0b01_00_11_10>(yy4, yy4));
                yy4 = _mm_add_ps(yy4, _mm_shuffle_ps::<0b10_11_00_01>(yy4, yy4));
                yy = _mm_cvtss_f32(yy4);
            }
            xb[n] = -100.0;
            xb[n + 1] = -100.0;
            xb[n + 2] = -100.0;
            y[n] = 100.0;
            y[n + 1] = 100.0;
            y[n + 2] = 100.0;
            if pulses_left > n as i32 + 3 {
                let tmp = pulses_left as f32;
                yy += tmp * tmp;
                yy += tmp * y[0];
                ib[0] += pulses_left;
                pulses_left = 0;
            }
            for _ in 0..pulses_left {
                yy += 1.0;
                let xy4 = _mm_set1_ps(xy);
                let yy4 = _mm_set1_ps(yy);
                let mut max = _mm_setzero_ps();
                let mut pos = _mm_setzero_si128();
                let mut count = _mm_set_epi32(3, 2, 1, 0);
                let mut j = 0;
                while j < n {
                    let x4 = _mm_add_ps(_mm_loadu_ps(xb.as_ptr().add(j)), xy4);
                    let y4 = _mm_rsqrt_ps(_mm_add_ps(_mm_loadu_ps(y.as_ptr().add(j)), yy4));
                    let r4 = _mm_mul_ps(x4, y4);
                    pos = _mm_max_epi16(pos, _mm_and_si128(count, _mm_castps_si128(_mm_cmpgt_ps(r4, max))));
                    max = _mm_max_ps(max, r4);
                    count = _mm_add_epi32(count, fours);
                    j += 4;
                }
                let mut max2 = _mm_max_ps(max, _mm_shuffle_ps::<0b01_00_11_10>(max, max));
                max2 = _mm_max_ps(max2, _mm_shuffle_ps::<0b10_11_00_01>(max2, max2));
                pos = _mm_and_si128(pos, _mm_castps_si128(_mm_cmpeq_ps(max, max2)));
                pos = _mm_max_epi16(pos, _mm_unpackhi_epi64(pos, pos));
                pos = _mm_max_epi16(pos, _mm_shufflelo_epi16::<0b01_00_11_10>(pos));
                let best = _mm_cvtsi128_si32(pos) as usize;
                xy += xb[best];
                yy += y[best];
                y[best] += 2.0;
                ib[best] += 1;
            }
            let mut j = 0;
            while j < n4 {
                let y4 = _mm_loadu_si128(ib.as_ptr().add(j) as *const __m128i);
                let s4 = _mm_castps_si128(_mm_loadu_ps(signy.as_ptr().add(j)));
                _mm_storeu_si128(ib.as_mut_ptr().add(j) as *mut __m128i, _mm_xor_si128(_mm_add_epi32(y4, s4), s4));
                j += 4;
            }
            iy[..n].copy_from_slice(&ib[..n]);
            yy
        }
    }

    /// `silk_inner_product_FLP_avx2` (FMA over doubles, two accumulators).
    pub fn silk_inner_product(a: &[f32], b: &[f32], n: usize) -> f64 {
        assert!(a.len() >= n && b.len() >= n);
        // SAFETY: AVX2+FMA checked by `supported()` before the mode can be enabled.
        unsafe { silk_inner_product_avx2(a, b, n) }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn silk_inner_product_avx2(a: &[f32], b: &[f32], n: usize) -> f64 {
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 7 < n {
            acc1 = _mm256_fmadd_pd(
                _mm256_cvtps_pd(_mm_loadu_ps(pa.add(i))),
                _mm256_cvtps_pd(_mm_loadu_ps(pb.add(i))),
                acc1,
            );
            acc2 = _mm256_fmadd_pd(
                _mm256_cvtps_pd(_mm_loadu_ps(pa.add(i + 4))),
                _mm256_cvtps_pd(_mm_loadu_ps(pb.add(i + 4))),
                acc2,
            );
            i += 8;
        }
        while i + 3 < n {
            acc1 = _mm256_fmadd_pd(
                _mm256_cvtps_pd(_mm_loadu_ps(pa.add(i))),
                _mm256_cvtps_pd(_mm_loadu_ps(pb.add(i))),
                acc1,
            );
            i += 4;
        }
        acc1 = _mm256_add_pd(acc1, acc2);
        acc1 = _mm256_add_pd(acc1, _mm256_permute2f128_pd::<1>(acc1, acc1));
        acc1 = _mm256_hadd_pd(acc1, acc1);
        let mut r = _mm256_cvtsd_f64(acc1);
        while i < n {
            r += a[i] as f64 * b[i] as f64;
            i += 1;
        }
        r
    }
}

/// Non-x86 stubs: the mode can never be enabled there.
#[cfg(not(target_arch = "x86_64"))]
mod stubs {}
