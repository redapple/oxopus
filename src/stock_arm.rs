//! The float kernels a stock arm64 libopus build runs in the encoder, for the encoder's
//! "stock arm64" mode (`OpusEncoder::set_stock_x86_kernels` on aarch64,
//! `stock_x86::arm_fma`). Stock arm64 libopus is clang with CMake defaults: NEON intrinsics on,
//! and `-ffp-contract=on`, so `vmlaq_f32` is redefined as `vfmaq_f32` and every `a * b + c` the C
//! source writes inside one expression is a fused multiply-add. Sources (libopus 1.6.1):
//! `celt/arm/pitch_neon_intr.c` (`celt_inner_prod_neon`, `dual_inner_prod_neon`) and
//! `celt/arm/celt_neon_intr.c` (`celt_pitch_xcorr_float_neon`, `xcorr_kernel_neon_float`).
//!
//! Each NEON lane is an independent chain of fused multiply-adds, so the scalar loops with
//! `f32::mul_add` give the same bits as the intrinsics; on aarch64 the public functions run
//! the intrinsics (`vfmaq_f32`, one rounding per lane, like `mul_add`) and the scalar loops
//! are the reference the tests hold them to.
#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]

/// `celt_inner_prod_neon`: four fused lanes over blocks of 4 (the 8-unrolled loop and the
/// one extra block feed the same lanes in index order), reduced as `(l0 + l2) + (l1 + l3)`
/// (`vadd_f32(low, high)` then `vpadd_f32`), then the tail fused onto the sum.
pub fn inner_prod(x: &[f32], y: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; `n` bounds every load.
    unsafe {
        neon::inner_prod(x, y)
    }
    #[cfg(not(target_arch = "aarch64"))]
    inner_prod_scalar(x, y)
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn inner_prod_scalar(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    let mut l = [0.0f32; 4];
    let mut i = 0;
    while i + 4 <= n {
        for k in 0..4 {
            l[k] = x[i + k].mul_add(y[i + k], l[k]);
        }
        i += 4;
    }
    let mut xy = (l[0] + l[2]) + (l[1] + l[3]);
    while i < n {
        xy = x[i].mul_add(y[i], xy);
        i += 1;
    }
    xy
}

/// `dual_inner_prod_neon`: two [`inner_prod`]s over the same `x` (same lane scheme).
pub fn dual_inner_prod(x: &[f32], y01: &[f32], y02: &[f32]) -> (f32, f32) {
    let n = x.len().min(y01.len()).min(y02.len());
    (inner_prod(&x[..n], &y01[..n]), inner_prod(&x[..n], &y02[..n]))
}

/// `celt_pitch_xcorr_float_neon`: lags in groups of 4 through `xcorr_kernel_neon_float`, whose
/// lane `k` is the fused chain `sum = fma(y[k + j], x[j], sum)` for `j` ascending (every branch
/// of the kernel consumes `x` in order); the lags left over (`max_pitch % 4`) through
/// `celt_inner_prod_neon`.
pub fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    assert!(x.len() >= len && xcorr.len() >= max_pitch && (max_pitch == 0 || y.len() >= max_pitch - 1 + len));
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; the assert bounds every access.
    unsafe {
        neon::pitch_xcorr(x, y, xcorr, len, max_pitch)
    }
    #[cfg(not(target_arch = "aarch64"))]
    pitch_xcorr_scalar(x, y, xcorr, len, max_pitch)
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn pitch_xcorr_scalar(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    let mut i = 0;
    while i + 3 < max_pitch {
        for k in 0..4 {
            let yk = &y[i + k..i + k + len];
            let mut s = 0.0f32;
            for j in 0..len {
                s = yk[j].mul_add(x[j], s);
            }
            xcorr[i + k] = s;
        }
        i += 4;
    }
    while i < max_pitch {
        xcorr[i] = inner_prod_scalar(&x[..len], &y[i..i + len]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// Same lane scheme as `inner_prod_scalar`: one accumulator vector, blocks of 4 in order.
    #[inline]
    pub(super) unsafe fn inner_prod(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        let (px, py) = (x.as_ptr(), y.as_ptr());
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= n {
            acc = vfmaq_f32(acc, vld1q_f32(px.add(i)), vld1q_f32(py.add(i)));
            acc = vfmaq_f32(acc, vld1q_f32(px.add(i + 4)), vld1q_f32(py.add(i + 4)));
            i += 8;
        }
        if i + 4 <= n {
            acc = vfmaq_f32(acc, vld1q_f32(px.add(i)), vld1q_f32(py.add(i)));
            i += 4;
        }
        let h = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
        let mut xy = vget_lane_f32::<0>(vpadd_f32(h, h));
        while i < n {
            xy = (*px.add(i)).mul_add(*py.add(i), xy);
            i += 1;
        }
        xy
    }

    /// `G` groups of four lags at once: lane `k` of group `g` is `s = fma(y[i + 4g + k + j], x[j], s)`
    /// for `j` ascending. One fused add has a latency of four cycles, so eight independent
    /// accumulators (32 lags) keep both FMA pipes busy where one or two groups left them idle.
    #[inline(always)]
    unsafe fn block<const G: usize>(px: *const f32, py: *const f32, pc: *mut f32, i: usize, len: usize) {
        let mut acc = [vdupq_n_f32(0.0); G];
        for j in 0..len {
            let xj = *px.add(j);
            for (g, a) in acc.iter_mut().enumerate() {
                *a = vfmaq_n_f32(*a, vld1q_f32(py.add(i + 4 * g + j)), xj);
            }
        }
        for (g, a) in acc.iter().enumerate() {
            vst1q_f32(pc.add(i + 4 * g), *a);
        }
    }

    /// Blocks of 32, 16, 8 and 4 lags (each lane its own sequential chain), then `inner_prod`.
    pub(super) unsafe fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
        let (px, py, pc) = (x.as_ptr(), y.as_ptr(), xcorr.as_mut_ptr());
        let mut i = 0;
        while i + 32 <= max_pitch {
            block::<8>(px, py, pc, i, len);
            i += 32;
        }
        if i + 16 <= max_pitch {
            block::<4>(px, py, pc, i, len);
            i += 16;
        }
        if i + 8 <= max_pitch {
            block::<2>(px, py, pc, i, len);
            i += 8;
        }
        if i + 4 <= max_pitch {
            block::<1>(px, py, pc, i, len);
            i += 4;
        }
        while i < max_pitch {
            *pc.add(i) = inner_prod(&x[..len], &y[i..i + len]);
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((*seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * if (*seed).is_multiple_of(13) { 3e4 } else { 2.0 }
    }

    /// The dispatched kernels (NEON on aarch64) against the scalar reference loops.
    #[test]
    fn kernels_match_scalar() {
        let mut seed = 9u32;
        let x: Vec<f32> = (0..1100).map(|_| rnd(&mut seed)).collect();
        let y: Vec<f32> = (0..1100).map(|_| rnd(&mut seed)).collect();
        for n in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 120, 241, 480, 960] {
            assert_eq!(inner_prod(&x[..n], &y[..n]).to_bits(), inner_prod_scalar(&x[..n], &y[..n]).to_bits(), "n {n}");
        }
        for (len, max_pitch) in [(0usize, 5usize), (1, 1), (5, 3), (16, 4), (17, 9), (120, 97), (240, 256), (480, 15)] {
            let (mut a, mut b) = (vec![7f32; max_pitch], vec![7f32; max_pitch]);
            pitch_xcorr(&x, &y, &mut a, len, max_pitch);
            pitch_xcorr_scalar(&x, &y, &mut b, len, max_pitch);
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "len {len} max {max_pitch}"
            );
        }
    }

    /// `fma(a, b, c)` in `xcorr_kernel_neon_float` is `vfmaq_lane_f32(c, y, x, lane)` = c + y*x:
    /// the product is commutative, so `y.mul_add(x, s)` and `x.mul_add(y, s)` agree.
    #[test]
    fn mul_add_commutes() {
        let v = [1.1f32, -3.7e-3, 2.5e5, -7.25, 1e-30];
        for &a in &v {
            for &b in &v {
                for &c in &v {
                    assert_eq!(a.mul_add(b, c).to_bits(), b.mul_add(a, c).to_bits());
                }
            }
        }
    }
}
