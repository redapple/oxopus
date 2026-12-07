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
use crate::fast_neon as be;
#[cfg(target_arch = "x86_64")]
use crate::fft_avx2 as be;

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
        crate::cpu::avx2_fma()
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
