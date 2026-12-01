//! Pulse vector decoding (`celt/cwrs.c`, `celt/vq.c`), float build.

use crate::mathops::{celt_cos_norm, celt_rsqrt};
use crate::pvq_table::{PVQ_U_DATA, PVQ_U_ROW};
use crate::range::RangeDecoder;

#[inline]
fn row(n: usize) -> &'static [u32] {
    &PVQ_U_DATA[PVQ_U_ROW[n]..]
}

#[inline]
fn pvq_u(n: usize, k: usize) -> u32 {
    row(n.min(k))[n.max(k)]
}

#[inline]
fn pvq_v(n: usize, k: usize) -> u32 {
    pvq_u(n, k).wrapping_add(pvq_u(n, k + 1))
}

/// Decodes a PVQ codeword index into `y` and returns sum(y^2) as float.
fn cwrsi(mut n: usize, mut k: usize, mut i: u32, y: &mut [i32]) -> f32 {
    let mut yy = 0f32;
    let mut out = 0usize;
    while n > 2 {
        if k >= n {
            let r = row(n);
            let mut p = r[k + 1];
            let s: i32 = -((i >= p) as i32);
            i -= p & s as u32;
            let k0 = k;
            let q = r[n];
            if q > i {
                k = n;
                loop {
                    k -= 1;
                    p = row(k)[n];
                    if p <= i {
                        break;
                    }
                }
            } else {
                p = r[k];
                while p > i {
                    k -= 1;
                    p = r[k];
                }
            }
            i -= p;
            let val = (k0 as i32 - k as i32 + s) ^ s;
            y[out] = val;
            out += 1;
            yy += (val as f32) * (val as f32);
        } else {
            let p = row(k)[n];
            let q = row(k + 1)[n];
            if p <= i && i < q {
                i -= p;
                y[out] = 0;
                out += 1;
            } else {
                let s: i32 = -((i >= q) as i32);
                i -= q & s as u32;
                let k0 = k;
                let mut p;
                loop {
                    k -= 1;
                    p = row(k)[n];
                    if p <= i {
                        break;
                    }
                }
                i -= p;
                let val = (k0 as i32 - k as i32 + s) ^ s;
                y[out] = val;
                out += 1;
                yy += (val as f32) * (val as f32);
            }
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
    yy += (val as f32) * (val as f32);
    // n == 1
    let s = -(i as i32);
    let val = (kk + s) ^ s;
    y[out] = val;
    yy += (val as f32) * (val as f32);
    yy
}

fn decode_pulses(y: &mut [i32], n: usize, k: usize, dec: &mut RangeDecoder) -> f32 {
    let idx = dec.uint(pvq_v(n, k));
    cwrsi(n, k, idx, y)
}

fn exp_rotation1(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    let ms = -s;
    if len <= stride {
        return;
    }
    #[allow(unused_mut)]
    let mut start = 0usize;
    #[cfg(target_arch = "x86_64")]
    if stride >= 8 && crate::fft_avx2::available() {
        start = unsafe { crate::fft_avx2::rot_forward(x, len, stride, c, s) };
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
    if stride >= 8 && crate::fft_avx2::available() {
        top = unsafe { crate::fft_avx2::rot_backward(x, top as usize, stride, c, s) };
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

/// Spreading rotation (`exp_rotation`), decoder direction only needs dir = -1.
pub fn exp_rotation(x: &mut [f32], len: usize, dir: i32, stride: usize, k: usize, spread: usize) {
    const SPREAD_FACTOR: [i32; 3] = [15, 10, 5];
    if 2 * k >= len || spread == 0 {
        return;
    }
    let factor = SPREAD_FACTOR[spread - 1];
    let gain = (1.0f32 * len as f32) / (len as i32 + factor * k as i32) as f32;
    let theta = 0.5f32 * (gain * gain);
    let c = celt_cos_norm(theta);
    let s = celt_cos_norm(1.0f32 - theta);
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
            exp_rotation1(xs, l, 1, c, s);
        } else {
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
) -> u32 {
    debug_assert!(k > 0 && n > 1);
    let iy = &mut iy[..n];
    let ryy = decode_pulses(iy, n, k, dec);
    let g = celt_rsqrt(ryy) * gain;
    for i in 0..n {
        x[i] = iy[i] as f32 * g;
    }
    exp_rotation(x, n, -1, b, k, spread);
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
    let mut e = 0f32;
    for v in x.iter() {
        e += v * v;
    }
    let e = 1e-15f32 + e;
    let g = celt_rsqrt(e) * gain;
    for v in x.iter_mut() {
        *v = g * *v;
    }
}
