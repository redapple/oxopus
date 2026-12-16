//! Fast-mode kernels behind one API.
//!
//! Fast mode (the encoder's `set_fast`, the decoder's `set_fast`) trades bit-exactness for
//! speed with FMA and blocked linear-recurrence scans. The two backends, AVX2+FMA
//! (`fft_avx2`, x86-64) and NEON (`fast_neon`, aarch64), have the same primitives with the same
//! signatures; this module gives them one safe interface, so the algorithms built from them
//! (`transient::transient_energy_fast`, `analysis::resampler_down2_hp_fast`,
//! `vq::exp_rotation`) are written once.
//!
//! The wrappers are safe functions over kernels that need AVX2+FMA on x86-64. They check the
//! CPU feature themselves (a cached atomic load), so they are sound whoever calls them; the
//! mode flags (`stock_x86::fast_supported`) keep them from being reached on other CPUs anyway.

use std::cell::RefCell;

#[cfg(target_arch = "aarch64")]
use crate::arch::fast_neon as be;
#[cfg(target_arch = "x86_64")]
use crate::celt::mdct::avx2 as be;

/// Blocks of at least this many samples use the blocked scan for the stride-1 spreading
/// rotation; shorter ones the FMA recurrence.
const ROT_SCAN_MIN: usize = 32;

/// Whether the CPU has what the backend kernels need (AVX2 and FMA on x86-64, NEON is baseline).
#[inline]
fn hw_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
}

/// Whether fast-mode kernels may run for a caller that was asked for fast mode: the decoder's
/// gate. On x86-64 that is AVX2+FMA unless `OXOPUS_NO_SIMD` is set; on aarch64 NEON is always there.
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

/// Calls a backend kernel: `unsafe` on x86-64 (target-feature functions), plain on aarch64.
macro_rules! kernel {
    ($call:expr) => {{
        assert!(hw_ok());
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: AVX2 and FMA were just checked.
            unsafe { $call }
        }
        #[cfg(target_arch = "aarch64")]
        {
            $call
        }
    }};
}

/// Per-thread scratch for the fast kernels (reused so the per-call buffers are not zeroed).
pub(crate) fn with_scratch<R>(f: impl FnOnce(&mut [f32]) -> R) -> R {
    thread_local! {
        static S: RefCell<Vec<f32>> = RefCell::new(vec![0.0; 8192]);
    }
    S.with(|s| f(&mut s.borrow_mut()))
}

/// `s[n] = a1 s[n-1] + a2 s[n-2] + u[n]` for `n in 0..u.len()` as a blocked scan, with
/// `carry = (s[-1], s[-2])`; returns `(s[last], s[last-1])`.
pub(crate) fn lin_rec2(a1: f32, a2: f32, u: &[f32], s: &mut [f32], carry: (f32, f32)) -> (f32, f32) {
    kernel!(be::lin_rec2(a1, a2, u, s, carry))
}

/// `e[i] = y[2i]^2 + y[2i+1]^2`.
pub(crate) fn pair_energy(y: &[f32], e: &mut [f32]) {
    kernel!(be::pair_energy(y, e))
}

/// `dst[i] = k * src[n - 1 - i]`.
pub(crate) fn rev_scale(src: &[f32], dst: &mut [f32], k: f32) {
    kernel!(be::rev_scale(src, dst, k))
}

/// `max(0, max(v))` for finite inputs.
pub(crate) fn max_pos(v: &[f32]) -> f32 {
    kernel!(be::max_pos(v))
}

/// Stride-1 spreading rotation of `x[..len]` with FMA. With `scan` the blocked-scan form is
/// used for `len >= ROT_SCAN_MIN`.
pub(crate) fn rot1(x: &mut [f32], len: usize, c: f32, s: f32, scan: bool) {
    if scan && len >= ROT_SCAN_MIN {
        kernel!(be::rot1_scan(x, c, s))
    } else {
        kernel!(be::rot1_fma(x, len, c, s))
    }
}

// ---------------------------------------------------------------------------
// Reassociated sums. Both the encoder's stock x86 mode and its fast mode sum in a different
// order than plain C: on x86-64 with the kernels a stock libopus build runs (`stock_x86`),
// on aarch64 with the NEON kernels of stock arm64 libopus (`stock_arm`) or, in fast mode, NEON FMA lanes. These forwarders give the call sites one
// name for both; they are safe functions whose callers are gated by `reassociated`.

/// Whether the current encode call uses the reassociated sums: stock or fast mode on x86-64,
/// fast mode on aarch64.
#[inline(always)]
pub(crate) fn reassociated() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::arch::stock_x86::active()
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::arch::stock_x86::not_exact()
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
        if crate::arch::stock_x86::arm_fma() {
            return crate::arch::stock_arm::inner_prod(x, y);
        }
        crate::arch::fast_neon::inner_prod(x, y)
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
        if crate::arch::stock_x86::arm_fma() {
            return crate::arch::stock_arm::dual_inner_prod(x, y01, y02);
        }
        crate::arch::fast_neon::dual_inner_prod(x, y01, y02)
    }
}

/// `celt_pitch_xcorr` in the reassociated order: `xcorr[i] = sum_j x[j] * y[i + j]`.
#[inline(always)]
pub(crate) fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    #[cfg(target_arch = "x86_64")]
    crate::arch::stock_x86::pitch_xcorr(x, y, xcorr, len, max_pitch);
    #[cfg(target_arch = "aarch64")]
    if crate::arch::stock_x86::arm_fma() {
        crate::arch::stock_arm::pitch_xcorr(x, y, xcorr, len, max_pitch);
    } else {
        crate::arch::fast_neon::pitch_xcorr(x, y, xcorr, len, max_pitch);
    }
}
