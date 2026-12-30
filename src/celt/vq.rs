//! Pulse vector decoding (`celt/cwrs.c`, `celt/vq.c`), float build.

use crate::arch::mathops::{celt_cos_norm, celt_rsqrt};
use crate::celt::pvq_table::{PVQ_U_DATA, PVQ_U_ROW};
use crate::rangecoder::dec::RangeDecoder;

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

/// Bounds of `DENSE_U`: it serves `icwrs_short` and `cwrsi_short` for n < `DENSE_N` and k + 1 < `DENSE_K`.
const DENSE_N: usize = 25;
const DENSE_K: usize = 64;
/// Zeros in front of each row of `DENSE_U`, so that k - 1 .. k - `DENSE_PAD` can be read for any k.
const DENSE_PAD: usize = 3;

/// U(n, k) for short vectors as a full rectangle, so that a lookup needs neither the min and max of
/// (n, k) nor a row offset. Entries too large for a `u32` wrap; no valid codeword reaches them.
/// U(n, k) is at `[n][DENSE_PAD + k]` (`dense`).
static DENSE_U: [[u32; DENSE_PAD + DENSE_K]; DENSE_N] = {
    let mut t = [[0u32; DENSE_PAD + DENSE_K]; DENSE_N];
    t[0][DENSE_PAD] = 1;
    let mut n = 1;
    while n < DENSE_N {
        let mut k = DENSE_PAD + 1;
        while k < DENSE_PAD + DENSE_K {
            t[n][k] = t[n - 1][k].wrapping_add(t[n][k - 1]).wrapping_add(t[n - 1][k - 1]);
            k += 1;
        }
        n += 1;
    }
    t
};

/// U(n, k - `back`) from row n of `DENSE_U`, `back` <= `DENSE_PAD`. The mask is there for the bounds
/// check: k < `DENSE_K`.
#[inline(always)]
fn dense(row: &[u32; DENSE_PAD + DENSE_K], k: usize, back: usize) -> u32 {
    row[(k & (DENSE_K - 1)) + DENSE_PAD - back]
}

/// Index of the pulse vector `y` (at least two values, `k` pulses) among those of its size.
pub(crate) fn icwrs(y: &[i32], k: usize) -> u32 {
    if y.len() < DENSE_N && k + 1 < DENSE_K {
        icwrs_short(y)
    } else {
        icwrs_any(y)
    }
}

/// `icwrs_any` on `DENSE_U`.
fn icwrs_short(y: &[i32]) -> u32 {
    let n = y.len();
    let mut i = (y[n - 1] < 0) as u32;
    let mut k = y[n - 1].unsigned_abs() as usize;
    for (row, &v) in DENSE_U[2..=n].iter().zip(y[..n - 1].iter().rev()) {
        i = i.wrapping_add(dense(row, k, 0));
        k += v.unsigned_abs() as usize;
        // added under a mask, as in `icwrs_any`
        i = i.wrapping_add(dense(row, k + 1, 0) & (v >> 31) as u32);
    }
    i
}

fn icwrs_any(y: &[i32]) -> u32 {
    let n = y.len();
    let mut j = n - 1;
    let mut i = (y[j] < 0) as u32;
    let mut k = y[j].unsigned_abs() as usize;
    loop {
        j -= 1;
        i = i.wrapping_add(pvq_u(n - j, k));
        k += y[j].unsigned_abs() as usize;
        // added under a mask rather than an `if`: the sign of a pulse is data, the branch
        // mispredicted about half the time
        let neg = ((y[j] < 0) as u32).wrapping_neg();
        i = i.wrapping_add(pvq_u(n - j, k + 1) & neg);
        if j == 0 {
            break;
        }
    }
    i
}

/// Decodes a PVQ codeword index into `y` and returns sum(y^2) as float.
fn cwrsi(n: usize, k: usize, i: u32, y: &mut [i32]) -> f32 {
    if (3..DENSE_N).contains(&n) && k + 1 < DENSE_K {
        cwrsi_short(k, i, &mut y[..n])
    } else {
        cwrsi_any(n, k, i, y)
    }
}

/// Magnitudes decoded by one pass over `TAIL3`: the last three values, for fewer than `TAIL_K` pulses.
const TAIL_K: usize = 16;
/// First entry of `TAIL3` for each k: the sum of V(3, j) = 4 j^2 + 2 over 0 < j < k, plus V(3, 0) = 1.
static TAIL_START: [u16; TAIL_K] = {
    let mut t = [0u16; TAIL_K];
    let (mut k, mut o) = (1, 1);
    while k < TAIL_K {
        t[k] = o as u16;
        o += 4 * k * k + 2;
        k += 1;
    }
    t
};
/// Every codeword of three values and k < `TAIL_K` pulses: the values as three `i8`, then sum(y^2).
static TAIL3: [u32; 4991] = {
    let mut t = [0u32; 4991];
    let (mut o, mut k0) = (0, 0);
    while k0 < TAIL_K {
        let size = if k0 == 0 { 1 } else { 4 * k0 * k0 + 2 };
        let mut idx = 0;
        while idx < size {
            let (mut i, mut k, mut n, mut e, mut yy) = (idx as u32, k0, 3, 0u32, 0u32);
            while n > 0 {
                let row = &DENSE_U[n];
                let neg = i >= row[DENSE_PAD + k + 1];
                if neg {
                    i -= row[DENSE_PAD + k + 1];
                }
                let mut kk = k;
                while row[DENSE_PAD + kk] > i {
                    kk -= 1;
                }
                i -= row[DENSE_PAD + kk];
                let m = (k - kk) as i32;
                e |= ((if neg { -m } else { m }) as u8 as u32) << (8 * (3 - n));
                yy += (m * m) as u32;
                k = kk;
                n -= 1;
            }
            t[o] = e | yy << 24;
            o += 1;
            idx += 1;
        }
        k0 += 1;
    }
    t
};

/// `cwrsi_any` on `DENSE_U`, for 3 <= n < `DENSE_N` and k + 1 < `DENSE_K`. The sign and the size of a
/// pulse are data, and branches on them mispredict (about once a value on music): sizes up to three are
/// selected without one, from loads that do not wait for `i`.
fn cwrsi_short(mut k: usize, mut i: u32, y: &mut [i32]) -> f32 {
    use std::hint::select_unpredictable as select;
    let mut step = |row: &[u32; DENSE_PAD + DENSE_K], k: &mut usize| {
        let k0 = *k;
        let p = dense(row, k0 + 1, 0);
        let s = -((i >= p) as i32);
        i -= p & s as u32;
        let (p0, p1, p2, p3) = (dense(row, k0, 0), dense(row, k0, 1), dense(row, k0, 2), dense(row, k0, 3));
        // U(n, k) grows with k, so these are true up to the size of the pulse
        let (a, b, c) = (p0 > i, p1 > i, p2 > i);
        let mut p = select(c, p3, select(b, p2, select(a, p1, p0)));
        let mut size = a as usize + b as usize + c as usize;
        while p > i {
            size += 1;
            p = dense(row, k0 - size, 0);
        }
        i -= p;
        *k = k0 - size;
        (size as i32 + s) ^ s
    };
    let (head, tail) = y.split_at_mut(y.len() - 3);
    let mut yy = 0i32;
    for (row, out) in DENSE_U[4..].iter().take(head.len()).rev().zip(head) {
        let v = step(row, &mut k);
        *out = v;
        yy += v * v;
    }
    if k < TAIL_K {
        let e = TAIL3[TAIL_START[k] as usize + i as usize];
        for (j, out) in tail.iter_mut().enumerate() {
            *out = (e >> (8 * j)) as i8 as i32;
        }
        return (yy + (e >> 24) as i32) as f32;
    }
    for (row, out) in DENSE_U[1..4].iter().rev().zip(tail) {
        let v = step(row, &mut k);
        *out = v;
        yy += v * v;
    }
    yy as f32
}

fn cwrsi_any(mut n: usize, mut k: usize, mut i: u32, y: &mut [i32]) -> f32 {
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

/// One step of the spreading rotation: `(x1, x2)` becomes `(c*x1 + ms*x2, c*x2 + s*x1)` with
/// `ms = -s`. With `F` (stock arm64 mode) clang fuses the second product of each sum: `fma(c, x2, s*x1)`.
#[inline(always)]
fn rot_pair<const F: bool>(x1: f32, x2: f32, c: f32, s: f32, ms: f32) -> (f32, f32) {
    if F {
        (c.mul_add(x1, ms * x2), c.mul_add(x2, s * x1))
    } else {
        (c * x1 + ms * x2, c * x2 + s * x1)
    }
}

/// `exp_rotation1` for a small stride `S` (1, 2 or 3). In the plain loops every step reads a value
/// that the step `S` before it stored, so each step waits for a store and a reload. Here the `S`
/// carried values stay in registers; each element still gets exactly the operations of the plain
/// loops, in the same order. Needs `len > S`.
#[inline(always)]
fn rotate_carry<const S: usize, const F: bool>(x: &mut [f32], len: usize, c: f32, s: f32) {
    use std::cell::Cell;
    let ms = -s;
    let cells = Cell::from_mut(&mut x[..len]).as_slice_of_cells();
    // Forward: step i rotates (x[i], x[i + S]), i in 0..len - S. A group is S consecutive steps;
    // carry[l] is the current x[i] of lane l, the freshly computed x[i + S] of the step before it.
    let steps = len - S;
    let groups = steps / S;
    let mut carry = [0.0f32; S];
    for (v, cell) in carry.iter_mut().zip(cells) {
        *v = cell.get();
    }
    let (lo, _) = cells[..groups * S].as_chunks::<S>();
    let (hi, _) = cells[S..S + groups * S].as_chunks::<S>();
    for (lo, hi) in lo.iter().zip(hi) {
        for l in 0..S {
            let (y1, y2) = rot_pair::<F>(carry[l], hi[l].get(), c, s, ms);
            lo[l].set(y1);
            carry[l] = y2;
        }
    }
    for l in 0..S {
        cells[groups * S + l].set(carry[l]);
    }
    for i in groups * S..steps {
        let (y1, y2) = rot_pair::<F>(cells[i].get(), cells[i + S].get(), c, s, ms);
        cells[i + S].set(y2);
        cells[i].set(y1);
    }
    // Backward: step i for i in (0..len - 2S).rev(); a group is the S steps of one chunk (they do
    // not depend on each other). carry[l] is the current x[i + S] of lane l (the x[i] the step S
    // above it computed).
    if len < 2 * S {
        return;
    }
    let top = len - 2 * S;
    let rem = top % S;
    for (l, v) in carry.iter_mut().enumerate() {
        *v = cells[top + l].get();
    }
    let (_, lo) = cells[..top].as_rchunks::<S>();
    let (_, hi) = cells[S..S + top].as_rchunks::<S>();
    for (lo, hi) in lo.iter().zip(hi).rev() {
        for l in 0..S {
            let (y1, y2) = rot_pair::<F>(lo[l].get(), carry[l], c, s, ms);
            hi[l].set(y2);
            carry[l] = y1;
        }
    }
    for l in 0..S {
        cells[rem + l].set(carry[l]);
    }
    for i in (0..rem).rev() {
        let (y1, y2) = rot_pair::<F>(cells[i].get(), cells[i + S].get(), c, s, ms);
        cells[i + S].set(y2);
        cells[i].set(y1);
    }
}

/// `exp_rotation1`: stock arm64 mode (`arm_fma`) chosen once per call, so exact mode keeps its loops.
fn exp_rotation1(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    if len <= stride {
        return;
    }
    if crate::arch::stock_x86::arm_fma() {
        exp_rotation1_f::<true>(x, len, stride, c, s);
    } else {
        exp_rotation1_f::<false>(x, len, stride, c, s);
    }
}

#[inline(always)]
fn exp_rotation1_f<const F: bool>(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    match stride {
        1 => return rotate_carry::<1, F>(x, len, c, s),
        2 => return rotate_carry::<2, F>(x, len, c, s),
        3 => return rotate_carry::<3, F>(x, len, c, s),
        _ => {}
    }
    let ms = -s;
    #[allow(unused_mut)]
    let mut start = 0usize;
    #[cfg(target_arch = "x86_64")]
    if !F && stride >= 4 && crate::arch::cpu::avx2() {
        start = unsafe {
            if stride >= 8 {
                crate::celt::mdct::avx2::rot_forward(x, len, stride, c, s)
            } else {
                crate::celt::mdct::avx2::rot_forward4(x, len, stride, c, s)
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if stride >= 4 && crate::arch::cpu::neon() {
        start = neon_rot_forward::<F>(x, len, stride, c, s);
    }
    for i in start..len - stride {
        let (y1, y2) = rot_pair::<F>(x[i], x[i + stride], c, s, ms);
        x[i + stride] = y2;
        x[i] = y1;
    }
    if len < 2 * stride + 1 {
        return;
    }
    #[allow(unused_mut)]
    let mut top = (len - 2 * stride - 1) as isize;
    #[cfg(target_arch = "x86_64")]
    if !F && stride >= 4 && crate::arch::cpu::avx2() {
        top = unsafe {
            if stride >= 8 {
                crate::celt::mdct::avx2::rot_backward(x, top as usize, stride, c, s)
            } else {
                crate::celt::mdct::avx2::rot_backward4(x, top as usize, stride, c, s)
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if stride >= 4 && crate::arch::cpu::neon() && top >= 0 {
        top = neon_rot_backward::<F>(x, top as usize, stride, c, s);
    }
    if top < 0 {
        return;
    }
    for i in (0..=top as usize).rev() {
        let (y1, y2) = rot_pair::<F>(x[i], x[i + stride], c, s, ms);
        x[i + stride] = y2;
        x[i] = y1;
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

/// Spreading rotation (`exp_rotation`), decoder direction only needs dir = -1.
#[allow(clippy::too_many_arguments)]
pub fn exp_rotation(x: &mut [f32], len: usize, dir: i32, stride: usize, k: usize, spread: usize, fast: bool) {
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
            rotate_stride1(xs, l, c, s, fast);
        } else {
            rotate_stride1(xs, l, c, -s, fast);
            if stride2 != 0 {
                exp_rotation1(xs, l, stride2, s, -c);
            }
        }
    }
}

/// The stride-1 rotation: in the decoder's fast mode the FMA kernels (see `fast::rot1`), else `exp_rotation1`.
fn rotate_stride1(xs: &mut [f32], l: usize, c: f32, s: f32, fast: bool) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if fast && l >= 2 && crate::arch::fast::available() {
        crate::arch::fast::rot1(xs, l, c, s);
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = fast;
    exp_rotation1(xs, l, 1, c, s);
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
    let e = 1e-15f32 + crate::arch::mathops::celt_inner_prod(x, x);
    let g = celt_rsqrt(e) * gain;
    for v in x.iter_mut() {
        *v *= g;
    }
}

/// `rot_pair` on four lanes: `(c*a + ms*b, c*b + s*a)`, the second product of each fused with `F`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn rot4<const F: bool>(
    a: std::arch::aarch64::float32x4_t,
    b: std::arch::aarch64::float32x4_t,
    vc: std::arch::aarch64::float32x4_t,
    vs: std::arch::aarch64::float32x4_t,
    vms: std::arch::aarch64::float32x4_t,
) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t) {
    use std::arch::aarch64::*;
    if F {
        (vfmaq_f32(vmulq_f32(vms, b), vc, a), vfmaq_f32(vmulq_f32(vs, a), vc, b))
    } else {
        (vaddq_f32(vmulq_f32(vc, a), vmulq_f32(vms, b)), vaddq_f32(vmulq_f32(vc, b), vmulq_f32(vs, a)))
    }
}

/// NEON forward pass of `exp_rotation1` for `stride >= 4`: 4 steps at a time
/// (steps within one block never depend on each other), same float ops per
/// element as the scalar loop (no FMLA). Returns the number of steps done.
#[cfg(target_arch = "aarch64")]
fn neon_rot_forward<const F: bool>(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) -> usize {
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
            let (na, nb) = rot4::<F>(a, b, vc, vs, vms);
            vst1q_f32(p.add(i + stride), nb);
            vst1q_f32(p.add(i), na);
            i += 4;
        }
        i
    }
}

/// Backward pass counterpart; returns the next step still to do (or -1..-4).
#[cfg(target_arch = "aarch64")]
fn neon_rot_backward<const F: bool>(x: &mut [f32], top: usize, stride: usize, c: f32, s: f32) -> isize {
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
            let (na, nb) = rot4::<F>(a, b, vc, vs, vms);
            vst1q_f32(p.add(lo + stride), nb);
            vst1q_f32(p.add(lo), na);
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

#[cfg(test)]
mod icwrs_tests {
    use super::*;

    /// Whether the libopus table stores U(n, k): it only holds the sizes that Opus uses.
    fn stored(n: usize, k: usize) -> bool {
        let r = n.min(k);
        let end = if r + 1 < PVQ_U_ROW.len() { PVQ_U_ROW[r + 1] + r + 1 } else { PVQ_U_DATA.len() };
        r < PVQ_U_ROW.len() && PVQ_U_ROW[r] + n.max(k) < end
    }

    /// Whether the codebook of size V(n, k) = U(n, k) + U(n, k + 1) exists: both stored, sum in 32 bits.
    fn valid(n: usize, k: usize) -> bool {
        stored(n, k) && stored(n, k + 1) && pvq_u(n, k).checked_add(pvq_u(n, k + 1)).is_some()
    }

    /// Both index functions agree, and `cwrsi` gives the vector back, for every short size that
    /// exists.
    #[test]
    fn icwrs_short_matches_any() {
        let mut seed = 9u32;
        let mut next = |m: usize| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize % m
        };
        let mut sizes = 0;
        for n in 2..DENSE_N {
            for k in (1..DENSE_K - 1).take_while(|&k| valid(n, k)) {
                assert_eq!(dense(&DENSE_U[n], k, 0), pvq_u(n, k), "{n} {k}");
                assert_eq!(dense(&DENSE_U[n], k + 1, 0), pvq_u(n, k + 1), "{n} {k}");
                sizes += 1;
                for _ in 0..50 {
                    let mut y = vec![0i32; n];
                    for _ in 0..k {
                        let p = next(n);
                        y[p] += if y[p] < 0 || (y[p] == 0 && next(2) == 1) { -1 } else { 1 };
                    }
                    let i = icwrs_any(&y);
                    assert_eq!(icwrs_short(&y), i, "{n} {k}");
                    let mut back = vec![0i32; n];
                    cwrsi(n, k, i, &mut back);
                    assert_eq!(back, y, "{n} {k}");
                    let mut any = vec![0i32; n];
                    let yy = cwrsi_any(n, k, i, &mut any);
                    assert_eq!((any, yy), (y, cwrsi(n, k, i, &mut back)), "{n} {k}");
                }
            }
        }
        assert!(sizes > 200, "{sizes}");
    }
}

#[cfg(test)]
mod rotation_tests {
    use super::*;

    /// The plain two-pass loops of libopus `exp_rotation1` (`F`: stock arm64's fused second product).
    fn plain<const F: bool>(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
        let ms = -s;
        let step = |x: &mut [f32], i: usize| {
            let (x1, x2) = (x[i], x[i + stride]);
            if F {
                x[i + stride] = c.mul_add(x2, s * x1);
                x[i] = c.mul_add(x1, ms * x2);
            } else {
                x[i + stride] = c * x2 + s * x1;
                x[i] = c * x1 + ms * x2;
            }
        };
        for i in 0..len - stride {
            step(x, i);
        }
        if len > 2 * stride {
            for i in (0..=len - 2 * stride - 1).rev() {
                step(x, i);
            }
        }
    }

    #[test]
    fn exp_rotation1_matches_plain_loops() {
        let mut seed = 11u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for len in 2..=176usize {
            for stride in 1..len.min(15) {
                let x0: Vec<f32> = (0..len + 3).map(|_| rnd()).collect();
                for (c, s) in [(0.83f32, 0.557f32), (0.2, -0.97), (-0.5, 0.31)] {
                    let (mut a, mut b) = (x0.clone(), x0.clone());
                    exp_rotation1_f::<false>(&mut a, len, stride, c, s);
                    plain::<false>(&mut b, len, stride, c, s);
                    assert!(
                        a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
                        "exact len {len} stride {stride}"
                    );
                    let (mut a, mut b) = (x0.clone(), x0.clone());
                    exp_rotation1_f::<true>(&mut a, len, stride, c, s);
                    plain::<true>(&mut b, len, stride, c, s);
                    assert!(
                        a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
                        "fused len {len} stride {stride}"
                    );
                }
            }
        }
    }
}
