//! Pulse vector decoding (`celt/cwrs.c`, `celt/vq.c`), float build.

use crate::mathops::{celt_cos_norm, celt_rsqrt};
use crate::pvq_table::{PVQ_U_DATA, PVQ_U_ROW};
use crate::range::RangeDecoder;

/// Row n of the U(n, k) table. Callers only use (n, k) pairs reachable from
/// valid CELT band sizes and pulse counts, which libopus also relies on.
#[inline(always)]
fn row(n: usize) -> *const u32 {
    debug_assert!(n < PVQ_U_ROW.len());
    unsafe { PVQ_U_DATA.as_ptr().add(*PVQ_U_ROW.get_unchecked(n)) }
}

#[inline(always)]
fn at(r: *const u32, k: usize) -> u32 {
    unsafe { *r.add(k) }
}

#[inline]
pub(crate) fn pvq_u(n: usize, k: usize) -> u32 {
    at(row(n.min(k)), n.max(k))
}

#[inline]
pub(crate) fn pvq_v(n: usize, k: usize) -> u32 {
    pvq_u(n, k).wrapping_add(pvq_u(n, k + 1))
}

/// Decodes a PVQ codeword index into `y` and returns sum(y^2) as float.
fn cwrsi(mut n: usize, mut k: usize, mut i: u32, y: &mut [i32]) -> f32 {
    // Integer sum of squares: exact, and equal to libopus's float sum since
    // it stays far below 2^24.
    let mut yy = 0i32;
    let mut out = 0usize;
    while n > 2 {
        if k == 0 {
            // Only zeros remain (the index is necessarily 0 here).
            y[out..out + n].fill(0);
            return yy as f32;
        }
        if k >= n {
            let r = row(n);
            let mut p = at(r, k + 1);
            let s: i32 = -((i >= p) as i32);
            i -= p & s as u32;
            let k0 = k;
            let q = at(r, n);
            if q > i {
                k = n;
                loop {
                    k -= 1;
                    p = at(row(k), n);
                    if p <= i {
                        break;
                    }
                }
            } else {
                p = at(r, k);
                while p > i {
                    k -= 1;
                    p = at(r, k);
                }
            }
            i -= p;
            let val = (k0 as i32 - k as i32 + s) ^ s;
            y[out] = val;
            out += 1;
            yy += val * val;
        } else {
            // Unified form of libopus's three cases (no pulse / positive /
            // negative): after removing the sign offset, the magnitude is
            // found by searching down from k (a zero gives kk == k).
            let q = at(row(k + 1), n);
            let s: i32 = -((i >= q) as i32);
            i -= q & s as u32;
            let mut kk = k;
            let mut p = at(row(kk), n);
            while p > i {
                kk -= 1;
                p = at(row(kk), n);
            }
            i -= p;
            let val = (k as i32 - kk as i32 + s) ^ s;
            k = kk;
            y[out] = val;
            out += 1;
            yy += val * val;
        }
        n -= 1;
    }
    // n == 2
    let p = 2 * k as u32 + 1;
    let s: i32 = -((i >= p) as i32);
    i -= p & s as u32;
    let k0 = k as i32;
    let kk = ((i + 1) >> 1) as i32;
    if kk != 0 {
        i -= 2 * kk as u32 - 1;
    }
    let val = (k0 - kk + s) ^ s;
    y[out] = val;
    out += 1;
    yy += val * val;
    // n == 1
    let s = -(i as i32);
    let val = (kk + s) ^ s;
    y[out] = val;
    yy += val * val;
    yy as f32
}

fn decode_pulses(y: &mut [i32], n: usize, k: usize, dec: &mut RangeDecoder) -> f32 {
    let idx = dec.uint(pvq_v(n, k));
    cwrsi(n, k, idx, y)
}

/// `exp_rotation1` for stride 1. Both passes are serial recurrences; keeping
/// the carried value in a register (instead of re-reading what the previous
/// step just stored) takes the store-forwarding latency off the critical path.
/// Same operations in the same order as the generic loops.
fn exp_rotation1_stride1(x: &mut [f32], c: f32, s: f32) {
    let ms = -s;
    let len = x.len();
    if len <= 1 {
        return;
    }
    // Forward: x[i+1] = c*x[i+1] + s*x[i]' (x[i]' = new value), x[i] from the old pair.
    let mut x1 = x[0];
    for i in 0..len - 1 {
        let x2 = x[i + 1];
        x[i] = c * x1 + ms * x2;
        x1 = c * x2 + s * x1;
    }
    x[len - 1] = x1;
    if len < 3 {
        return;
    }
    // Backward from i = len - 3: the carried value is the freshly written x[i+1].
    let mut x2 = x[len - 2];
    for i in (0..=len - 3).rev() {
        let x1 = x[i];
        x[i + 1] = c * x2 + s * x1;
        x2 = c * x1 + ms * x2;
    }
    x[0] = x2;
}

fn exp_rotation1(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    let ms = -s;
    if len <= stride {
        return;
    }
    if stride == 1 {
        exp_rotation1_stride1(&mut x[..len], c, s);
        return;
    }
    #[allow(unused_mut)]
    let mut start = 0usize;
    #[cfg(target_arch = "x86_64")]
    if stride >= 4 && crate::fft_avx2::available() {
        start = unsafe {
            if stride >= 8 {
                crate::fft_avx2::rot_forward(x, len, stride, c, s)
            } else {
                crate::fft_avx2::rot_forward4(x, len, stride, c, s)
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if stride >= 4 && crate::neon_enabled() {
        start = neon_rot_forward(x, len, stride, c, s);
    }
    for i in start..len - stride {
        let x1 = x[i];
        let x2 = x[i + stride];
        x[i + stride] = c * x2 + s * x1;
        x[i] = c * x1 + ms * x2;
    }
    if len < 2 * stride + 1 {
        return;
    }
    #[allow(unused_mut)]
    let mut top = (len - 2 * stride - 1) as isize;
    #[cfg(target_arch = "x86_64")]
    if stride >= 4 && crate::fft_avx2::available() {
        top = unsafe {
            if stride >= 8 {
                crate::fft_avx2::rot_backward(x, top as usize, stride, c, s)
            } else {
                crate::fft_avx2::rot_backward4(x, top as usize, stride, c, s)
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if stride >= 4 && crate::neon_enabled() && top >= 0 {
        top = neon_rot_backward(x, top as usize, stride, c, s);
    }
    if top < 0 {
        return;
    }
    for i in (0..=top as usize).rev() {
        let x1 = x[i];
        let x2 = x[i + stride];
        x[i + stride] = c * x2 + s * x1;
        x[i] = c * x1 + ms * x2;
    }
}

/// (cos, sin) of the spreading angle for a band of `len` with `fk` =
/// factor * K. Pure function of two small ints, memoised in a small
/// direct-mapped cache (values are computed exactly as in libopus).
fn rotation_coefs(len: i32, fk: i32) -> (f32, f32) {
    use std::cell::RefCell;
    thread_local! {
        static CACHE: RefCell<[(u32, f32, f32); 1024]> = const { RefCell::new([(u32::MAX, 0.0, 0.0); 1024]) };
    }
    let key = ((len as u32) << 16) | fk as u32;
    let slot = ((key.wrapping_mul(0x9E37_79B1)) >> 22) as usize;
    CACHE.with(|c| {
        let mut c = c.borrow_mut();
        let e = c[slot];
        if e.0 == key {
            return (e.1, e.2);
        }
        let gain = (1.0f32 * len as f32) / (len + fk) as f32;
        let theta = 0.5f32 * (gain * gain);
        let co = celt_cos_norm(theta);
        let si = celt_cos_norm(1.0f32 - theta);
        c[slot] = (key, co, si);
        (co, si)
    })
}

/// Encoder fast mode: bands at least this long use the blocked-scan rotation.
const ROT_SCAN_MIN: usize = 32;

/// Spreading rotation (`exp_rotation`), decoder direction only needs dir = -1.
#[allow(clippy::too_many_arguments)]
pub fn exp_rotation(x: &mut [f32], len: usize, dir: i32, stride: usize, k: usize, spread: usize, fast: bool) {
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = fast;
    const SPREAD_FACTOR: [i32; 3] = [15, 10, 5];
    if 2 * k >= len || spread == 0 {
        return;
    }
    let factor = SPREAD_FACTOR[spread - 1];
    let (c, s) = rotation_coefs(len as i32, factor * k as i32);
    let mut stride2 = 0usize;
    if len >= 8 * stride {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }
    let l = len / stride;
    for i in 0..stride {
        let xs = &mut x[i * l..(i + 1) * l];
        if dir < 0 {
            if stride2 != 0 {
                exp_rotation1(xs, l, stride2, s, c);
            }
            #[cfg(target_arch = "x86_64")]
            if fast && l >= 2 && crate::fft_avx2::fma_available() {
                unsafe {
                    if l >= ROT_SCAN_MIN && crate::stock_x86::fast() {
                        crate::fft_avx2::rot1_scan(xs, c, s)
                    } else {
                        crate::fft_avx2::rot1_fma(xs, l, c, s)
                    }
                };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if fast && l >= 2 {
                if l >= ROT_SCAN_MIN {
                    crate::fast_neon::rot1_scan(xs, c, s)
                } else {
                    crate::fast_neon::rot1_fma(xs, l, c, s)
                }
                continue;
            }
            exp_rotation1(xs, l, 1, c, s);
        } else {
            #[cfg(target_arch = "x86_64")]
            if fast && l >= 2 && crate::fft_avx2::fma_available() {
                unsafe {
                    if l >= ROT_SCAN_MIN && crate::stock_x86::fast() {
                        crate::fft_avx2::rot1_scan(xs, c, -s)
                    } else {
                        crate::fft_avx2::rot1_fma(xs, l, c, -s)
                    }
                };
            } else {
                exp_rotation1(xs, l, 1, c, -s);
            }
            #[cfg(target_arch = "aarch64")]
            if fast && l >= 2 {
                if l >= ROT_SCAN_MIN {
                    crate::fast_neon::rot1_scan(xs, c, -s)
                } else {
                    crate::fast_neon::rot1_fma(xs, l, c, -s)
                }
            } else {
                exp_rotation1(xs, l, 1, c, -s);
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            exp_rotation1(xs, l, 1, c, -s);
            if stride2 != 0 {
                exp_rotation1(xs, l, stride2, s, -c);
            }
        }
    }
}

/// Decodes K pulses into `x` (length n), normalised to `gain`; returns the
/// collapse mask over `b` blocks (`alg_unquant`).
#[allow(clippy::too_many_arguments)]
pub fn alg_unquant(
    x: &mut [f32],
    n: usize,
    k: usize,
    spread: usize,
    b: usize,
    dec: &mut RangeDecoder,
    gain: f32,
    iy: &mut [i32; 176],
    fast: bool,
) -> u32 {
    debug_assert!(k > 0 && n > 1);
    let iy = &mut iy[..n];
    let ryy = decode_pulses(iy, n, k, dec);
    let g = celt_rsqrt(ryy) * gain;
    for i in 0..n {
        x[i] = iy[i] as f32 * g;
    }
    exp_rotation(x, n, -1, b, k, spread, fast);
    if b <= 1 {
        return 1;
    }
    let n0 = n / b;
    let mut mask = 0u32;
    for i in 0..b {
        let mut tmp = 0i32;
        for j in 0..n0 {
            tmp |= iy[i * n0 + j];
        }
        mask |= ((tmp != 0) as u32) << i;
    }
    mask
}

/// Scales `x` to norm `gain` (`renormalise_vector`).
pub fn renormalise_vector(x: &mut [f32], gain: f32) {
    // celt_inner_prod_norm(X, X): serial (plain C) or SSE (encoder stock x86 mode)
    let e = 1e-15f32 + crate::mathops::celt_inner_prod(x, x);
    let g = celt_rsqrt(e) * gain;
    for v in x.iter_mut() {
        *v *= g;
    }
}

/// NEON forward pass of `exp_rotation1` for `stride >= 4`: 4 steps at a time
/// (steps within one block never depend on each other), same float ops per
/// element as the scalar loop (no FMLA). Returns the number of steps done.
#[cfg(target_arch = "aarch64")]
fn neon_rot_forward(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) -> usize {
    use std::arch::aarch64::*;
    assert!(stride >= 4 && len <= x.len());
    // SAFETY: NEON is baseline; i + stride + 4 <= len.
    unsafe {
        let p = x.as_mut_ptr();
        let (vc, vs, vms) = (vdupq_n_f32(c), vdupq_n_f32(s), vdupq_n_f32(-s));
        let mut i = 0;
        while i + 4 <= len - stride {
            let a = vld1q_f32(p.add(i));
            let b = vld1q_f32(p.add(i + stride));
            vst1q_f32(p.add(i + stride), vaddq_f32(vmulq_f32(vc, b), vmulq_f32(vs, a)));
            vst1q_f32(p.add(i), vaddq_f32(vmulq_f32(vc, a), vmulq_f32(vms, b)));
            i += 4;
        }
        i
    }
}

/// Backward pass counterpart; returns the next step still to do (or -1..-4).
#[cfg(target_arch = "aarch64")]
fn neon_rot_backward(x: &mut [f32], top: usize, stride: usize, c: f32, s: f32) -> isize {
    use std::arch::aarch64::*;
    assert!(stride >= 4 && top + stride < x.len());
    // SAFETY: lo + stride + 4 <= top + stride + 1 <= x.len().
    unsafe {
        let p = x.as_mut_ptr();
        let (vc, vs, vms) = (vdupq_n_f32(c), vdupq_n_f32(s), vdupq_n_f32(-s));
        let mut hi = top as isize;
        while hi - 3 >= 0 {
            let lo = (hi - 3) as usize;
            let a = vld1q_f32(p.add(lo));
            let b = vld1q_f32(p.add(lo + stride));
            vst1q_f32(p.add(lo + stride), vaddq_f32(vmulq_f32(vc, b), vmulq_f32(vs, a)));
            vst1q_f32(p.add(lo), vaddq_f32(vmulq_f32(vc, a), vmulq_f32(vms, b)));
            hi -= 4;
        }
        hi
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_tests {
    use super::*;

    fn scalar(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
        let ms = -s;
        for i in 0..len - stride {
            let (x1, x2) = (x[i], x[i + stride]);
            x[i + stride] = c * x2 + s * x1;
            x[i] = c * x1 + ms * x2;
        }
        if len < 2 * stride + 1 {
            return;
        }
        for i in (0..=len - 2 * stride - 1).rev() {
            let (x1, x2) = (x[i], x[i + stride]);
            x[i + stride] = c * x2 + s * x1;
            x[i] = c * x1 + ms * x2;
        }
    }

    #[test]
    fn rotation_neon_matches_scalar() {
        let mut seed = 7u32;
        for len in 5..=176 {
            for stride in 4..len {
                let x0: Vec<f32> = (0..len)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
                    })
                    .collect();
                let (c, s) = (0.83f32, 0.557f32);
                let mut a = x0.clone();
                let mut b = x0.clone();
                exp_rotation1(&mut a, len, stride, c, s);
                scalar(&mut b, len, stride, c, s);
                assert_eq!(
                    a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "len {len} stride {stride}"
                );
            }
        }
    }
}
