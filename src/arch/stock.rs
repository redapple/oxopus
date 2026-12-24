//! Reassociated sums behind one API.
//!
//! The encoder's stock mode sums in a different order than plain C: on x86-64 with the kernels a
//! stock libopus build runs (`stock_x86`), on aarch64 with the NEON kernels of stock arm64
//! libopus (`stock_arm`). These forwarders give the call sites one name for both; they are safe
//! functions whose callers are gated by [`reassociated`].

/// Whether the current call uses the reassociated sums: the encoder's stock mode (or, on
/// aarch64, the decoder's fast mode, which shares its fused paths).
#[inline(always)]
pub(crate) fn reassociated() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::arch::stock_x86::active()
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::arch::stock_x86::arm_fma()
    }
}

/// `celt_inner_prod` in the reassociated order.
#[inline(always)]
pub(crate) fn inner_prod(x: &[f32], y: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        crate::arch::stock_x86::inner_prod(x, y)
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::arch::stock_arm::inner_prod(x, y)
    }
}

/// `dual_inner_prod` in the reassociated order.
#[inline(always)]
pub(crate) fn dual_inner_prod(x: &[f32], y01: &[f32], y02: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        crate::arch::stock_x86::dual_inner_prod(x, y01, y02)
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::arch::stock_arm::dual_inner_prod(x, y01, y02)
    }
}

/// `celt_pitch_xcorr` in the reassociated order: `xcorr[i] = sum_j x[j] * y[i + j]`.
#[inline(always)]
pub(crate) fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    #[cfg(target_arch = "x86_64")]
    crate::arch::stock_x86::pitch_xcorr(x, y, xcorr, len, max_pitch);
    #[cfg(target_arch = "aarch64")]
    crate::arch::stock_arm::pitch_xcorr(x, y, xcorr, len, max_pitch);
}
