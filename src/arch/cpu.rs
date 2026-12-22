//! Runtime CPU-feature predicates, in one place.
//!
//! Every SIMD dispatch in the crate asks one of these. `OXOPUS_NO_SIMD` (any value) turns the
//! SIMD kernels off so the scalar path can be checked against them; it is read once, because
//! `getenv` per call showed up in profiles. The answers are cached for the process lifetime.

/// AVX2 kernels usable: the CPU has AVX2 and `OXOPUS_NO_SIMD` is not set.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::arch::is_x86_feature_detected!("avx2") && std::env::var_os("OXOPUS_NO_SIMD").is_none())
}

/// AVX2 and FMA kernels usable (decoder and encoder fast modes): [`avx2`] plus the FMA feature.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx2_fma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| avx2() && std::arch::is_x86_feature_detected!("fma"))
}

/// NEON kernels usable: baseline on aarch64, off when `OXOPUS_NO_SIMD` is set.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn neon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXOPUS_NO_SIMD").is_none())
}

/// The target's baseline SIMD (SSE2, NEON) usable: off when `OXOPUS_NO_SIMD` is set.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
pub(crate) fn baseline_simd() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXOPUS_NO_SIMD").is_none())
}
