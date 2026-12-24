//! The decoder's fast mode (`OpusDecoder::set_fast`, not bit-exact): the stride-1 spreading
//! rotation with fused multiply-adds, on AVX2+FMA (`celt::mdct::avx2`) and NEON (`fast_neon`).

/// Whether the CPU has what [`rot1`] needs: AVX2 and FMA on x86-64 (unless `OXOPUS_NO_SIMD` is
/// set), nothing beyond the baseline on aarch64.
#[inline]
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::arch::cpu::avx2_fma()
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
}

/// Stride-1 spreading rotation of `x[..len]` with FMA; on aarch64 bands of 32 samples and more
/// run both recurrences as blocked scans. Only where [`available`].
pub(crate) fn rot1(x: &mut [f32], len: usize, c: f32, s: f32) {
    let x = &mut x[..len];
    assert!(len >= 2 && available());
    #[cfg(target_arch = "x86_64")]
    // SAFETY: AVX2 and FMA were just checked; `x` has `len` elements.
    unsafe {
        crate::celt::mdct::avx2::rot1_fma(x, len, c, s)
    }
    #[cfg(target_arch = "aarch64")]
    if len >= 32 {
        crate::arch::fast_neon::rot1_scan(x, c, s)
    } else {
        crate::arch::fast_neon::rot1_fma(x, len, c, s)
    }
}
