//! The float kernels a stock arm64 libopus build runs in the encoder, for the encoder's
//! "stock arm64" mode (`OpusEncoder::set_stock_x86_kernels` on aarch64,
//! `stock_x86::arm_fma`). Stock arm64 libopus is clang with CMake defaults: NEON intrinsics on,
//! and `-ffp-contract=on`, so `vmlaq_f32` is redefined as `vfmaq_f32` and every `a * b + c` the C
//! source writes inside one expression is a fused multiply-add. Sources (libopus 1.6.1):
//! `celt/arm/pitch_neon_intr.c` (`celt_inner_prod_neon`, `dual_inner_prod_neon`) and
//! `celt/arm/celt_neon_intr.c` (`celt_pitch_xcorr_float_neon`, `xcorr_kernel_neon_float`).
//!
//! Each NEON lane is an independent chain of fused multiply-adds, so these scalar loops with
//! `f32::mul_add` (one `fmadd` on aarch64) give the same bits as the intrinsics.
#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]

/// `celt_inner_prod_neon`: four fused lanes over blocks of 4 (the 8-unrolled loop and the
/// one extra block feed the same lanes in index order), reduced as `(l0 + l2) + (l1 + l3)`
/// (`vadd_f32(low, high)` then `vpadd_f32`), then the tail fused onto the sum.
pub fn inner_prod(x: &[f32], y: &[f32]) -> f32 {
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
        xcorr[i] = inner_prod(&x[..len], &y[i..i + len]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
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
