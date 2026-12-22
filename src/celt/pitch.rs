//! Pitch estimation for the encoder's prefilter (`celt/pitch.c`,
//! `_celt_autocorr`, `_celt_lpc`), float build, plain C operation order.

use crate::arch::scratch::Buf;

/// Whether the encode call sums in the reassociated order (see `fast::reassociated`).
#[inline(always)]
fn stock() -> bool {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        crate::arch::fast::reassociated()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// `celt_inner_prod` (plain C, or SSE in the encoder's stock x86 mode).
fn inner_prod(x: &[f32], y: &[f32], n: usize) -> f32 {
    crate::arch::mathops::celt_inner_prod(&x[..n], &y[..n])
}

/// `celt_pitch_xcorr_c`: every output is a sequential sum.
pub(crate) fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    assert!(x.len() >= len && xcorr.len() >= max_pitch);
    assert!(max_pitch == 0 || y.len() >= max_pitch - 1 + len);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if crate::arch::fast::reassociated() {
        crate::arch::fast::pitch_xcorr(x, y, xcorr, len, max_pitch);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() {
        // SAFETY: AVX2 detected; the asserts above bound every access.
        unsafe { xcorr_avx2(x, y, xcorr, len, max_pitch) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        // SAFETY: NEON is baseline on aarch64; the asserts above bound every access.
        unsafe { xcorr_neon(x, y, xcorr, len, max_pitch) };
        return;
    }
    for i in 0..max_pitch {
        xcorr[i] = inner_prod(x, &y[i..], len);
    }
}

/// NEON counterpart of `xcorr_avx2`: 16, then 4 outputs per step, the rest
/// scalar. Separate multiply and add (no FMLA), so the result is bit-identical.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn xcorr_neon(x: &[f32], y: &[f32], out: &mut [f32], len: usize, n_out: usize) {
    use std::arch::aarch64::*;
    let (xp, yp, op) = (x.as_ptr(), y.as_ptr(), out.as_mut_ptr());
    let mut i = 0;
    while i + 16 <= n_out {
        let mut a = [vdupq_n_f32(0.0); 4];
        for j in 0..len {
            let xv = vdupq_n_f32(*xp.add(j));
            let p = yp.add(i + j);
            for (k, acc) in a.iter_mut().enumerate() {
                *acc = vaddq_f32(*acc, vmulq_f32(xv, vld1q_f32(p.add(4 * k))));
            }
        }
        for (k, acc) in a.iter().enumerate() {
            vst1q_f32(op.add(i + 4 * k), *acc);
        }
        i += 16;
    }
    if i + 8 <= n_out {
        // two independent chains (the fine pass of `pitch_search` asks for 8 lags)
        let (mut a, mut b) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        for j in 0..len {
            let xv = vdupq_n_f32(*xp.add(j));
            let p = yp.add(i + j);
            a = vaddq_f32(a, vmulq_f32(xv, vld1q_f32(p)));
            b = vaddq_f32(b, vmulq_f32(xv, vld1q_f32(p.add(4))));
        }
        vst1q_f32(op.add(i), a);
        vst1q_f32(op.add(i + 4), b);
        i += 8;
    }
    while i + 4 <= n_out {
        let mut a = vdupq_n_f32(0.0);
        for j in 0..len {
            a = vaddq_f32(a, vmulq_f32(vdupq_n_f32(*xp.add(j)), vld1q_f32(yp.add(i + j))));
        }
        vst1q_f32(op.add(i), a);
        i += 4;
    }
    for i in i..n_out {
        out[i] = inner_prod(x, &y[i..], len);
    }
}

/// Same sums as the scalar loop, 8 (or 32) outputs per step: each lane
/// accumulates `x[j] * y[i + j]` for ascending `j` with a separate multiply
/// and add (no FMA), so the result is bit-identical.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xcorr_avx2(x: &[f32], y: &[f32], out: &mut [f32], len: usize, n_out: usize) {
    use std::arch::x86_64::*;
    let xp = x.as_ptr();
    let yp = y.as_ptr();
    let mut i = 0;
    while i + 32 <= n_out {
        let (mut a0, mut a1, mut a2, mut a3) =
            (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        for j in 0..len {
            let xv = _mm256_set1_ps(*xp.add(j));
            let p = yp.add(i + j);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(xv, _mm256_loadu_ps(p)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(xv, _mm256_loadu_ps(p.add(8))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(xv, _mm256_loadu_ps(p.add(16))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(xv, _mm256_loadu_ps(p.add(24))));
        }
        let o = out.as_mut_ptr().add(i);
        _mm256_storeu_ps(o, a0);
        _mm256_storeu_ps(o.add(8), a1);
        _mm256_storeu_ps(o.add(16), a2);
        _mm256_storeu_ps(o.add(24), a3);
        i += 32;
    }
    while i + 8 <= n_out {
        let mut a = _mm256_setzero_ps();
        for j in 0..len {
            let xv = _mm256_set1_ps(*xp.add(j));
            a = _mm256_add_ps(a, _mm256_mul_ps(xv, _mm256_loadu_ps(yp.add(i + j))));
        }
        _mm256_storeu_ps(out.as_mut_ptr().add(i), a);
        i += 8;
    }
    if i < n_out {
        // 1..=7 remaining outputs in one vector: masked loads never touch
        // memory past the last valid output, masked-out lanes stay zero.
        let t = n_out - i;
        let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(t as i32), lane);
        let mut a = _mm256_setzero_ps();
        for j in 0..len {
            let xv = _mm256_set1_ps(*xp.add(j));
            a = _mm256_add_ps(a, _mm256_mul_ps(xv, _mm256_maskload_ps(yp.add(i + j), mask)));
        }
        _mm256_maskstore_ps(out.as_mut_ptr().add(i), mask, a);
    }
}

fn celt_autocorr4(x: &[f32], ac: &mut [f32; 5], n: usize) {
    let lag = 4usize;
    let fast_n = n - lag;
    pitch_xcorr(x, x, ac, fast_n, lag + 1);
    for k in 0..=lag {
        let mut d = 0.0f32;
        for i in k + fast_n..n {
            d += x[i] * x[i - k];
        }
        ac[k] += d;
    }
}

fn celt_lpc4(lpc: &mut [f32; 4], ac: &[f32; 5]) {
    let p = 4;
    let mut error = ac[0];
    *lpc = [0.0; 4];
    if ac[0] > 1e-10f32 {
        for i in 0..p {
            let mut rr = 0.0f32;
            for j in 0..i {
                rr += lpc[j] * ac[i - j];
            }
            rr += ac[i + 1];
            let r = -(rr / error);
            lpc[i] = r;
            for j in 0..(i + 1) >> 1 {
                let tmp1 = lpc[j];
                let tmp2 = lpc[i - 1 - j];
                lpc[j] = tmp1 + r * tmp2;
                lpc[i - 1 - j] = tmp2 + r * tmp1;
            }
            error = error - (r * r) * error;
            if error <= 0.001f32 * ac[0] {
                break;
            }
        }
    }
}

fn celt_fir5(x: &mut [f32], num: &[f32; 5], n: usize) {
    // An FIR: every output reads only inputs, so blocks of outputs are
    // independent. The AVX2 path computes 8 outputs per step from a copy of the
    // input, with the scalar sum order per lane.
    #[cfg(target_arch = "x86_64")]
    let simd = crate::arch::cpu::avx2();
    #[cfg(target_arch = "aarch64")]
    let simd = crate::arch::cpu::neon();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if (16..=1024).contains(&n) && simd {
        let mut src = [0.0f32; 1029];
        src[5..5 + n].copy_from_slice(&x[..n]);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 detected; src has 5 leading zeros (the zero memories) and n + 5 <= 1029.
        let done = unsafe { fir5_avx2(&src, x, num, n) };
        #[cfg(target_arch = "aarch64")]
        let done = fir5_neon(&src, x, num, n);
        let (mut mem0, mut mem1, mut mem2, mut mem3, mut mem4) =
            (src[done + 4], src[done + 3], src[done + 2], src[done + 1], src[done]);
        for i in done..n {
            let xi = src[i + 5];
            let mut sum = xi;
            sum += num[0] * mem0;
            sum += num[1] * mem1;
            sum += num[2] * mem2;
            sum += num[3] * mem3;
            sum += num[4] * mem4;
            mem4 = mem3;
            mem3 = mem2;
            mem2 = mem1;
            mem1 = mem0;
            mem0 = xi;
            x[i] = sum;
        }
        return;
    }
    let (mut mem0, mut mem1, mut mem2, mut mem3, mut mem4) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for i in 0..n {
        let mut sum = x[i];
        sum += num[0] * mem0;
        sum += num[1] * mem1;
        sum += num[2] * mem2;
        sum += num[3] * mem3;
        sum += num[4] * mem4;
        mem4 = mem3;
        mem3 = mem2;
        mem2 = mem1;
        mem1 = mem0;
        mem0 = x[i];
        x[i] = sum;
    }
}

/// `src[i + 5]` is input sample `i`, `src[0..5]` are zeros. Returns the number of
/// outputs written (a multiple of 8).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fir5_avx2(src: &[f32; 1029], x: &mut [f32], num: &[f32; 5], n: usize) -> usize {
    use std::arch::x86_64::*;
    let k: [__m256; 5] = std::array::from_fn(|j| _mm256_set1_ps(num[j]));
    let p = src.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        let mut sum = _mm256_loadu_ps(p.add(i + 5));
        for (j, kj) in k.iter().enumerate() {
            // mem_j = x[i - 1 - j]
            sum = _mm256_add_ps(sum, _mm256_mul_ps(*kj, _mm256_loadu_ps(p.add(i + 4 - j))));
        }
        _mm256_storeu_ps(x.as_mut_ptr().add(i), sum);
        i += 8;
    }
    i
}

/// `x_lp[i] (+)= 0.25 * x[2i - 1] + 0.25 * x[2i + 1] + 0.5 * x[2i]` for `i` in
/// `1..`, 8 outputs per step (per lane the scalar expression). Returns the first
/// `i` left to the scalar loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn downsample2_avx2(x: &[f32], x_lp: &mut [f32], len: usize, accumulate: bool) -> usize {
    use std::arch::x86_64::*;
    let q = _mm256_set1_ps(0.25);
    let h = _mm256_set1_ps(0.5);
    let idx = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    let mut i = 1;
    // reads x[2i - 1 ..= 2i + 16]
    while i + 8 <= len && 2 * i + 17 <= x.len() {
        let p = x.as_ptr().add(2 * i - 1);
        // a = x[2i-1+0..8], b = x[2i-1+8..16]: odd offsets are x[2i-1+2m], even x[2i+2m]
        let a = _mm256_permutevar8x32_ps(_mm256_loadu_ps(p), idx);
        let b = _mm256_permutevar8x32_ps(_mm256_loadu_ps(p.add(8)), idx);
        // lo halves hold elements 0,2,4,6 (x[2i-1+2m]); hi halves 1,3,5,7 (x[2i+2m])
        let prev = _mm256_permute2f128_ps::<0x20>(a, b); // x[2(i+l) - 1]
        let mid = _mm256_permute2f128_ps::<0x31>(a, b); // x[2(i+l)]
        let c = _mm256_permutevar8x32_ps(_mm256_loadu_ps(p.add(2)), idx);
        let d = _mm256_permutevar8x32_ps(_mm256_loadu_ps(p.add(10)), idx);
        let nxt = _mm256_permute2f128_ps::<0x20>(c, d); // x[2(i+l) + 1]
        let v = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(q, prev), _mm256_mul_ps(q, nxt)), _mm256_mul_ps(h, mid));
        let o = x_lp.as_mut_ptr().add(i);
        if accumulate {
            _mm256_storeu_ps(o, _mm256_add_ps(_mm256_loadu_ps(o), v));
        } else {
            _mm256_storeu_ps(o, v);
        }
        i += 8;
    }
    i
}

/// Stock arm64 `pitch_downsample` 2:1 filter, four outputs per step from `i = 1`:
/// `x_lp[i] (+)= fma(0.5, x[2i], fma(0.25, x[2i-1], 0.25 * x[2i+1]))`, each lane the scalar
/// expression. Returns the first index it did not do (the caller finishes the rest).
#[cfg(target_arch = "aarch64")]
fn downsample2_fma_neon(x: &[f32], x_lp: &mut [f32], len: usize, add: bool) -> usize {
    use std::arch::aarch64::*;
    assert!(x.len() >= 2 * len && x_lp.len() >= len);
    let mut i = 1;
    // SAFETY: NEON is baseline; for i + 4 <= len the loads read x[2i - 2 .. 2i + 8) (inside
    // 2 * len) and the load/store touches x_lp[i .. i + 4).
    unsafe {
        let (q, h) = (vdupq_n_f32(0.25), vdupq_n_f32(0.5));
        while i + 4 <= len {
            let float32x4x2_t(_, prev) = vld2q_f32(x.as_ptr().add(2 * i - 2));
            let float32x4x2_t(even, next) = vld2q_f32(x.as_ptr().add(2 * i));
            let t = vfmaq_f32(vmulq_f32(next, q), prev, q);
            let mut r = vfmaq_f32(t, even, h);
            if add {
                r = vaddq_f32(vld1q_f32(x_lp.as_ptr().add(i)), r);
            }
            vst1q_f32(x_lp.as_mut_ptr().add(i), r);
            i += 4;
        }
    }
    i
}

/// Stock arm64 `celt_fir5`, four outputs per step on a zero-padded copy of the input (the
/// filter reads the original previous inputs, the scalar loop keeps them in `m0..m4`):
/// `sum = fma(num[4], m4, ... fma(num[0], m0, x))`. Returns the outputs done and the five
/// original inputs before that point, newest first, for the scalar tail.
#[cfg(target_arch = "aarch64")]
fn fir5_fma_neon(x: &mut [f32], num: &[f32; 5]) -> (usize, [f32; 5]) {
    use std::arch::aarch64::*;
    const MAX: usize = 1100;
    let len = x.len();
    if len < 4 || len > MAX {
        return (0, [0.0; 5]);
    }
    let mut tmp = [0.0f32; MAX + 8];
    tmp[8..8 + len].copy_from_slice(x);
    let done = len & !3;
    // SAFETY: NEON is baseline; for i + 4 <= len the loads read tmp[i + 3 .. i + 12) <= len + 8.
    unsafe {
        let c = num.map(|v| vdupq_n_f32(v));
        let mut i = 0;
        while i + 4 <= len {
            let p = tmp.as_ptr().add(8 + i);
            let mut sum = vfmaq_f32(vld1q_f32(p), vld1q_f32(p.sub(1)), c[0]);
            sum = vfmaq_f32(sum, vld1q_f32(p.sub(2)), c[1]);
            sum = vfmaq_f32(sum, vld1q_f32(p.sub(3)), c[2]);
            sum = vfmaq_f32(sum, vld1q_f32(p.sub(4)), c[3]);
            sum = vfmaq_f32(sum, vld1q_f32(p.sub(5)), c[4]);
            vst1q_f32(x.as_mut_ptr().add(i), sum);
            i += 4;
        }
    }
    let at = |k: usize| tmp[8 + done - k];
    (done, [at(1), at(2), at(3), at(4), at(5)])
}

/// `pitch_downsample` as clang builds it for arm64 (stock arm64 mode): `.25a + .25b + .5c` as
/// `fma(.5, c, fma(.25, a, .25*b))`, the lag window `ac -= (ac*w)*w` as `fma(-(ac*w), w, ac)`,
/// `_celt_autocorr`'s tail sums 8-wide unfused with a fused remainder, `_celt_lpc` (order 4, so
/// always scalar) and `celt_fir5` fused.
fn pitch_downsample_fma(x: &[&[f32]], x_lp: &mut [f32], len: usize) {
    let x0 = x[0];
    #[allow(unused_mut)]
    let mut first = 1;
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        first = downsample2_fma_neon(x0, x_lp, len, false);
    }
    for i in first..len {
        x_lp[i] = 0.5f32.mul_add(x0[2 * i], 0.25f32.mul_add(x0[2 * i - 1], 0.25f32 * x0[2 * i + 1]));
    }
    x_lp[0] = 0.25f32.mul_add(x0[1], 0.5f32 * x0[0]);
    if let Some(x1) = x.get(1) {
        #[allow(unused_mut)]
        let mut first = 1;
        #[cfg(target_arch = "aarch64")]
        if crate::arch::cpu::neon() {
            first = downsample2_fma_neon(x1, x_lp, len, true);
        }
        for i in first..len {
            x_lp[i] += 0.5f32.mul_add(x1[2 * i], 0.25f32.mul_add(x1[2 * i - 1], 0.25f32 * x1[2 * i + 1]));
        }
        x_lp[0] += 0.25f32.mul_add(x1[1], 0.5f32 * x1[0]);
    }
    // _celt_autocorr, lag 4: the NEON xcorr (stock_arm) then the tails
    let mut ac = [0.0f32; 5];
    let fast_n = len - 4;
    pitch_xcorr(x_lp, x_lp, &mut ac, fast_n, 5);
    for k in 0..=4 {
        let m = len - (k + fast_n);
        let fused_from = if m >= 8 { m & !7 } else { 0 };
        let mut d = 0.0f32;
        for i in k + fast_n..k + fast_n + fused_from {
            d += x_lp[i] * x_lp[i - k];
        }
        for i in k + fast_n + fused_from..len {
            d = x_lp[i].mul_add(x_lp[i - k], d);
        }
        ac[k] += d;
    }
    ac[0] *= 1.0001f32;
    for i in 1..=4 {
        let w = 0.008f32 * i as f32;
        ac[i] = (-(ac[i] * w)).mul_add(w, ac[i]);
    }
    // _celt_lpc, order 4
    let mut lpc = [0.0f32; 4];
    let mut error = ac[0];
    if ac[0] > 1e-10f32 {
        for i in 0..4 {
            let mut rr = 0.0f32;
            for j in 0..i {
                rr = lpc[j].mul_add(ac[i - j], rr);
            }
            rr += ac[i + 1];
            let r = -(rr / error);
            lpc[i] = r;
            for j in 0..(i + 1) >> 1 {
                let (tmp1, tmp2) = (lpc[j], lpc[i - 1 - j]);
                lpc[j] = r.mul_add(tmp2, tmp1);
                lpc[i - 1 - j] = r.mul_add(tmp1, tmp2);
            }
            error = (-(r * r)).mul_add(error, error);
            if error <= 0.001f32 * ac[0] {
                break;
            }
        }
    }
    let mut tmp = 1.0f32;
    for l in lpc.iter_mut() {
        tmp *= 0.9f32;
        *l *= tmp;
    }
    let c1 = 0.8f32;
    let num = [
        lpc[0] + 0.8f32,
        c1.mul_add(lpc[0], lpc[1]),
        c1.mul_add(lpc[1], lpc[2]),
        c1.mul_add(lpc[2], lpc[3]),
        c1 * lpc[3],
    ];
    // celt_fir5, fused chain
    #[allow(unused_mut)]
    let mut done = 0usize;
    #[allow(unused_mut)]
    let mut mem = [0.0f32; 5];
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        (done, mem) = fir5_fma_neon(&mut x_lp[..len], &num);
    }
    let [mut m0, mut m1, mut m2, mut m3, mut m4] = mem;
    for v in x_lp[done..len].iter_mut() {
        let xi = *v;
        let mut sum = num[0].mul_add(m0, xi);
        sum = num[1].mul_add(m1, sum);
        sum = num[2].mul_add(m2, sum);
        sum = num[3].mul_add(m3, sum);
        sum = num[4].mul_add(m4, sum);
        m4 = m3;
        m3 = m2;
        m2 = m1;
        m1 = m0;
        m0 = xi;
        *v = sum;
    }
}

/// `pitch_downsample` with factor 2: `x` holds one slice per channel.
pub fn pitch_downsample(x: &[&[f32]], x_lp: &mut [f32], len: usize) {
    if crate::arch::stock_x86::arm_fma() {
        return pitch_downsample_fma(x, x_lp, len);
    }
    let c = x.len();
    let factor = 2;
    let offset = factor / 2;
    let x0 = x[0];
    #[cfg(target_arch = "x86_64")]
    let simd = crate::arch::cpu::avx2();
    #[cfg(target_arch = "aarch64")]
    let simd = crate::arch::cpu::neon();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let simd = false;
    let mut first = 1;
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: AVX2 detected; reads stay at or below index 2 * i + 16 < x0.len().
        first = unsafe { downsample2_avx2(x0, x_lp, len, false) };
    }
    #[cfg(target_arch = "aarch64")]
    if simd {
        first = downsample2_neon(x0, x_lp, len, false);
    }
    for i in first..len {
        x_lp[i] = 0.25f32 * x0[factor * i - offset] + 0.25f32 * x0[factor * i + offset] + 0.5f32 * x0[factor * i];
    }
    x_lp[0] = 0.25f32 * x0[offset] + 0.5f32 * x0[0];
    if c == 2 {
        let x1 = x[1];
        let mut first = 1;
        #[cfg(target_arch = "x86_64")]
        if simd {
            // SAFETY: as above.
            first = unsafe { downsample2_avx2(x1, x_lp, len, true) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd {
            first = downsample2_neon(x1, x_lp, len, true);
        }
        for i in first..len {
            x_lp[i] += 0.25f32 * x1[factor * i - offset] + 0.25f32 * x1[factor * i + offset] + 0.5f32 * x1[factor * i];
        }
        x_lp[0] += 0.25f32 * x1[offset] + 0.5f32 * x1[0];
    }
    let mut ac = [0.0f32; 5];
    celt_autocorr4(x_lp, &mut ac, len);
    // Noise floor -40 dB, then lag windowing.
    ac[0] *= 1.0001f32;
    for i in 1..=4 {
        ac[i] -= ac[i] * (0.008f32 * i as f32) * (0.008f32 * i as f32);
    }
    let mut lpc = [0.0f32; 4];
    celt_lpc4(&mut lpc, &ac);
    let mut tmp = 1.0f32;
    for l in lpc.iter_mut() {
        tmp *= 0.9f32;
        *l *= tmp;
    }
    let c1 = 0.8f32;
    let lpc2 = [lpc[0] + 0.8f32, lpc[1] + c1 * lpc[0], lpc[2] + c1 * lpc[1], lpc[3] + c1 * lpc[2], c1 * lpc[3]];
    celt_fir5(x_lp, &lpc2, len);
}

fn find_best_pitch(xcorr: &[f32], y: &[f32], len: usize, max_pitch: usize) -> [usize; 2] {
    if crate::arch::stock_x86::arm_fma() {
        find_best_pitch_f::<true>(xcorr, y, len, max_pitch)
    } else {
        find_best_pitch_f::<false>(xcorr, y, len, max_pitch)
    }
}

/// `find_best_pitch` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
fn find_best_pitch_f<const F: bool>(xcorr: &[f32], y: &[f32], len: usize, max_pitch: usize) -> [usize; 2] {
    // Lags past the last positive xcorr never change the result (their only effect is on
    // `syy`, which nothing reads afterwards), so stop there. The second `pitch_search` call
    // has nonzero xcorr only around twice the coarse picks.
    let end = xcorr[..max_pitch].iter().rposition(|&v| v > 0.0).map_or(0, |p| p + 1);
    #[cfg(target_arch = "x86_64")]
    let simd = crate::arch::cpu::avx2();
    #[cfg(target_arch = "aarch64")]
    let simd = crate::arch::cpu::neon();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if (16..=SYY_MAX).contains(&end) && simd {
        let mut syys = Buf::new(end);
        window_energies::<F>(y, len, &mut syys);
        return scan(&xcorr[..end], &syys);
    }
    let mut syy = first_energy::<F>(y, len);
    let mut st = BestPitch::new();
    for i in 0..end {
        st.step(xcorr[i], syy, i);
        syy += energy_step::<F>(y[i + len], y[i]);
        syy = crate::arch::mathops::max32(1.0, syy);
    }
    st.best_pitch
}

/// The picks of the `find_best_pitch` loop over `xcorr` and the window energies `syys`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn scan(xcorr: &[f32], syys: &[f32]) -> [usize; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        assert!(crate::arch::cpu::avx2());
        // SAFETY: AVX2 checked.
        unsafe { best_pitch_scan_avx2(xcorr, syys) }
    }
    #[cfg(target_arch = "aarch64")]
    best_pitch_scan_neon(xcorr, syys)
}

/// `Syy` of `find_best_pitch` before the first lag.
fn first_energy<const F: bool>(y: &[f32], len: usize) -> f32 {
    let mut syy = 1.0f32;
    // stock arm64: clang vectorizes this sum 8 wide unfused with a fused remainder, and fuses
    // the update's `y2*y2 - y1*y1` as `fma(y2, y2, -(y1*y1))`
    let fma = F;
    let fused_from = if !fma {
        len
    } else if len >= 8 {
        len & !7
    } else {
        0
    };
    for &v in &y[..fused_from] {
        syy += v * v;
    }
    for &v in &y[fused_from..len] {
        syy = v.mul_add(v, syy);
    }
    syy
}

/// What the window energy gains from one lag to the next.
#[inline(always)]
fn energy_step<const F: bool>(a: f32, b: f32) -> f32 {
    crate::arch::mathops::madd(a, a, -(b * b), F)
}

/// `Syy` of `find_best_pitch` at each lag.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn window_energies<const F: bool>(y: &[f32], len: usize, syys: &mut [f32]) {
    // The clamp to 1.0 almost never fires (syy is an energy plus 1), so run the
    // recurrence as plain adds (half the latency of add + max) and redo it with the
    // clamp if any step went below 1.0 (NaN compares false, as max32 keeps it too).
    let end = syys.len();
    let mut d = Buf::new(end);
    for i in 0..end {
        d[i] = energy_step::<F>(y[i + len], y[i]);
    }
    let s0 = first_energy::<F>(y, len);
    let (mut syy, mut low) = (s0, false);
    for i in 0..end {
        syys[i] = syy;
        syy += d[i];
        low |= syy < 1.0;
    }
    if low {
        syy = s0;
        for i in 0..end {
            syys[i] = syy;
            syy = crate::arch::mathops::max32(1.0, syy + d[i]);
        }
    }
}

/// The coarse pass of `pitch_search` in exact mode: `find_best_pitch` over the serial `xcorr`,
/// without computing most of it. Fused sums (`arch::bound`) rank the lags; only those that could
/// be among the best two get their serial sums, and the rest stay at 0, which the scan skips. A lag
/// left out scores below both picks by more than the error, so in the full scan it would only
/// ever hold a place until they came. `None` when the kernel is missing or the margins mean nothing.
fn coarse_best(x: &[f32], y: &[f32], max_pitch: usize) -> Option<[usize; 2]> {
    use crate::arch::bound;
    let len = x.len();
    if len > 1024 || max_pitch > SYY_MAX || !bound::has_xcorr(max_pitch) {
        return None;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let (mut xcorr, mut syys) = (Buf::new(max_pitch), Buf::new(max_pitch));
        bound::xcorr(x, y, &mut xcorr);
        window_energies::<false>(y, len, &mut syys);
        let [first, second] = scan(&xcorr, &syys);
        // a lone positive lag: any other that is positive in the serial sums would come second
        if first == second {
            return None;
        }
        let xx = bound::dot(x, x);
        let lag = max_pitch + len - 1;
        let total = bound::dot(&y[..lag], &y[..lag]);
        // The score of a lag, xcorr / sqrt(syy), is off by at most `err`: |xcorr error| <= REL_1K *
        // |x| |y window|, and `syy` is that window's energy + 1, give or take the drift of its
        // recurrence, REL * total. Where that drift matters (a quiet window next to loud ones)
        // the lag gets its serial sum in any case; the two picks must not be such lags.
        let quiet = 2.0f32 * bound::REL * total;
        if !(xx < 1e15 && total < 1e15 && syys[first] > quiet && syys[second] > quiet && xcorr[second] > 0.0) {
            return None;
        }
        let err = 1.6f32 * bound::REL_1K * xx.sqrt();
        let score = xcorr[second] / syys[second].sqrt();
        let floor = 0.999_99f32 * (score - 2.1f32 * err);
        // `score > 1e-2` keeps the squares below far from underflow
        if !(score > 1e-2 && floor > 0.5f32 * score) {
            return None;
        }
        let t = floor * floor;
        // serial sums, 8 lags side by side, for the blocks with a candidate
        let mut at = 0;
        while at < max_pitch {
            let start = at.min(max_pitch - 8);
            let block: &mut [f32; 8] = (&mut xcorr[start..start + 8]).try_into().unwrap();
            let energy: &[f32; 8] = syys[start..start + 8].try_into().unwrap();
            let mut keep = [false; 8];
            for l in 0..8 {
                keep[l] = (block[l] >= 0.0 && block[l] * block[l] >= t * energy[l]) | (energy[l] <= quiet);
            }
            let mut serial = [0.0f32; 8];
            if keep != [false; 8] {
                pitch_xcorr(x, &y[start..], &mut serial, len, 8);
            }
            for l in at - start..8 {
                block[l] = if keep[l] { serial[l] } else { 0.0 };
            }
            at = start + 8;
        }
        Some(scan(&xcorr, &syys))
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    None
}

/// Longest lag range the AVX2 `find_best_pitch` keeps `syy` for (CELT uses at most 490).
const SYY_MAX: usize = 1024;

struct BestPitch {
    best_num: [f32; 2],
    best_den: [f32; 2],
    best_pitch: [usize; 2],
}

impl BestPitch {
    fn new() -> Self {
        BestPitch { best_num: [-1.0, -1.0], best_den: [0.0, 0.0], best_pitch: [0, 1] }
    }

    /// One iteration of the `find_best_pitch` loop body (before the `syy` update).
    #[inline(always)]
    fn step(&mut self, x: f32, syy: f32, i: usize) {
        if x > 0.0 {
            let xcorr16 = x * 1e-12f32;
            let num = xcorr16 * xcorr16;
            if num * self.best_den[1] > self.best_num[1] * syy {
                if num * self.best_den[0] > self.best_num[0] * syy {
                    self.best_num[1] = self.best_num[0];
                    self.best_den[1] = self.best_den[0];
                    self.best_pitch[1] = self.best_pitch[0];
                    self.best_num[0] = num;
                    self.best_den[0] = syy;
                    self.best_pitch[0] = i;
                } else {
                    self.best_num[1] = num;
                    self.best_den[1] = syy;
                    self.best_pitch[1] = i;
                }
            }
        }
    }
}

/// Eight lags at a time: each lane evaluates the scalar test against the best pair as it
/// stands at the start of the block. Lanes before the first hit would have failed in the
/// scalar loop too (same operands), and from the first hit on the block is replayed
/// serially, so the picks are those of the scalar loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn best_pitch_scan_avx2(xcorr: &[f32], syys: &[f32]) -> [usize; 2] {
    use std::arch::x86_64::*;
    let n = xcorr.len().min(syys.len());
    let mut st = BestPitch::new();
    let zero = _mm256_setzero_ps();
    let scale = _mm256_set1_ps(1e-12f32);
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n bounds both loads.
        let (x, s) = unsafe { (_mm256_loadu_ps(xcorr.as_ptr().add(i)), _mm256_loadu_ps(syys.as_ptr().add(i))) };
        let xc = _mm256_mul_ps(x, scale);
        let num = _mm256_mul_ps(xc, xc);
        let lhs = _mm256_mul_ps(num, _mm256_set1_ps(st.best_den[1]));
        let rhs = _mm256_mul_ps(_mm256_set1_ps(st.best_num[1]), s);
        let hit = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(x, zero), _mm256_cmp_ps::<_CMP_GT_OQ>(lhs, rhs));
        let m = _mm256_movemask_ps(hit) as u32;
        if m != 0 {
            for j in i + m.trailing_zeros() as usize..i + 8 {
                st.step(xcorr[j], syys[j], j);
            }
        }
        i += 8;
    }
    for j in i..n {
        st.step(xcorr[j], syys[j], j);
    }
    st.best_pitch
}

/// The fine pass of `pitch_search` in plain-C order: `xcorr[i] = max(-1, sum_j x[j] * y[i + j])`
/// for the lags `i` within 2 of `2 * best[0]` or `2 * best[1]`, 0 elsewhere. Each window is
/// computed as a block of up to 8 consecutive lags by `pitch_xcorr` (one sequential sum per
/// lane, as `celt_inner_prod`), so the 5-10 serial sums run side by side instead of one after
/// the other; the extra lags of a block are discarded.
fn fine_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, best: [usize; 2]) {
    let half = xcorr.len();
    xcorr.fill(0.0);
    let win = |b: usize| ((2 * b).saturating_sub(2), (2 * b + 3).min(half));
    let (mut w0, mut w1) = (win(best[0]), win(best[1]));
    if w0.0 > w1.0 {
        std::mem::swap(&mut w0, &mut w1);
    }
    let ranges = if w1.0 <= w0.1 { [(w0.0, w0.1.max(w1.1)), (0, 0)] } else { [w0, w1] };
    let mut tmp = [0.0f32; 16];
    for (lo, hi) in ranges {
        if lo >= hi {
            continue;
        }
        // widen to 8 lags (16 when the windows merged) inside [0, half)
        let w = if hi - lo > 8 { 16 } else { 8 }.min(half);
        let start = lo.min(half - w);
        let w = w.max(hi - start);
        pitch_xcorr(x, &y[start..], &mut tmp[..w], len, w);
        for i in lo..hi {
            xcorr[i] = crate::arch::mathops::max32(-1.0, tmp[i - start]);
        }
    }
}

/// `pitch_search`: `x_lp` and `y` as in the C code (`y` starts at the same
/// buffer, `x_lp` is `y[max_period/2..]`).
pub fn pitch_search(x_lp: &[f32], y: &[f32], len: usize, max_pitch: usize) -> i32 {
    let lag = len + max_pitch;
    let (mut x_lp4, mut y_lp4) = (Buf::new(len >> 2), Buf::new(lag >> 2));
    for (o, v) in x_lp4.iter_mut().zip(x_lp.iter().step_by(2)) {
        *o = *v;
    }
    for (o, v) in y_lp4.iter_mut().zip(y.iter().step_by(2)) {
        *o = *v;
    }
    let mut xcorr = Buf::new(max_pitch >> 1);
    let mut best = match coarse_best(&x_lp4, &y_lp4, max_pitch >> 2) {
        Some(best) => best,
        None => {
            pitch_xcorr(&x_lp4, &y_lp4, &mut xcorr, len >> 2, max_pitch >> 2);
            find_best_pitch(&xcorr, &y_lp4, len >> 2, max_pitch >> 2)
        }
    };
    let half = max_pitch >> 1;
    if stock() {
        // the stock / fast kernels sum each lag on its own
        for i in 0..half {
            xcorr[i] = 0.0;
            if (i as i32 - 2 * best[0] as i32).abs() > 2 && (i as i32 - 2 * best[1] as i32).abs() > 2 {
                continue;
            }
            let sum = inner_prod(x_lp, &y[i..], len >> 1);
            xcorr[i] = crate::arch::mathops::max32(-1.0, sum);
        }
    } else {
        fine_xcorr(x_lp, y, &mut xcorr[..half], len >> 1, best);
    }
    best = find_best_pitch(&xcorr, y, len >> 1, max_pitch >> 1);
    let offset = if best[0] > 0 && best[0] < (max_pitch >> 1) - 1 {
        let (a, b, c) = (xcorr[best[0] - 1], xcorr[best[0]], xcorr[best[0] + 1]);
        if (c - a) > 0.7f32 * (b - a) {
            1
        } else if (a - c) > 0.7f32 * (b - c) {
            -1
        } else {
            0
        }
    } else {
        0
    };
    2 * best[0] as i32 - offset
}

fn compute_pitch_gain(xy: f32, xx: f32, yy: f32) -> f32 {
    xy / crate::arch::mathops::celt_sqrt(crate::arch::mathops::madd(xx, yy, 1.0f32, crate::arch::stock_x86::arm_fma()))
}

const SECOND_CHECK: [i32; 16] = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2];

/// Eight independent sequential dot products `sum_i x[base+i] * x[base+i-lag]`.
fn dots8(x: &[f32], base: usize, n: usize, lags: [usize; 8]) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        return dots8_neon(x, base, n, lags);
    }
    dots8_scalar(x, base, n, lags)
}

fn dots8_scalar(x: &[f32], base: usize, n: usize, lags: [usize; 8]) -> [f32; 8] {
    let xs = &x[base..base + n];
    let ys: [&[f32]; 8] = std::array::from_fn(|m| &x[base - lags[m]..base - lags[m] + n]);
    let mut acc = [0.0f32; 8];
    for i in 0..n {
        let xi = xs[i];
        for m in 0..8 {
            acc[m] += xi * ys[m][i];
        }
    }
    acc
}

/// [`dots8_scalar`] on NEON: per block of 4 samples, one contiguous load per lag, the products
/// `x[i] * y_m[i]` (as in the scalar loop), then a 4x4 transpose so that one vector add per sample
/// adds to the 4 sums of lags 0..3 (and one to lags 4..7), samples in order: the same operations
/// in the same order as the scalar loop, so the sums are equal bit for bit.
#[cfg(target_arch = "aarch64")]
fn dots8_neon(x: &[f32], base: usize, n: usize, lags: [usize; 8]) -> [f32; 8] {
    use std::arch::aarch64::*;
    let xs = &x[base..base + n];
    let ys: [&[f32]; 8] = std::array::from_fn(|m| &x[base - lags[m]..base - lags[m] + n]);
    let mut acc = [0.0f32; 8];
    // SAFETY: NEON is baseline; every load reads 4 floats at i with i + 4 <= n of a slice of length n.
    unsafe {
        let tr = |a: float32x4_t, b: float32x4_t, c: float32x4_t, d: float32x4_t| {
            let (t0, t1) = (vtrn1q_f32(a, b), vtrn2q_f32(a, b)); // [a0 b0 a2 b2], [a1 b1 a3 b3]
            let (t2, t3) = (vtrn1q_f32(c, d), vtrn2q_f32(c, d));
            let z = |p: float32x4_t, q: float32x4_t, hi: bool| {
                let (p, q) = (vreinterpretq_f64_f32(p), vreinterpretq_f64_f32(q));
                vreinterpretq_f32_f64(if hi { vzip2q_f64(p, q) } else { vzip1q_f64(p, q) })
            };
            [z(t0, t2, false), z(t1, t3, false), z(t0, t2, true), z(t1, t3, true)]
        };
        let (mut lo, mut hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i + 4 <= n {
            let xv = vld1q_f32(xs.as_ptr().add(i));
            let p: [float32x4_t; 8] = std::array::from_fn(|m| vmulq_f32(xv, vld1q_f32(ys[m].as_ptr().add(i))));
            for t in tr(p[0], p[1], p[2], p[3]) {
                lo = vaddq_f32(lo, t);
            }
            for t in tr(p[4], p[5], p[6], p[7]) {
                hi = vaddq_f32(hi, t);
            }
            i += 4;
        }
        vst1q_f32(acc.as_mut_ptr(), lo);
        vst1q_f32(acc.as_mut_ptr().add(4), hi);
        for i in i..n {
            let xi = xs[i];
            for m in 0..8 {
                acc[m] += xi * ys[m][i];
            }
        }
    }
    acc
}

/// The gain a subharmonic candidate of `remove_doubling` has to exceed.
#[allow(clippy::too_many_arguments)]
fn doubling_threshold(
    k: i32,
    t1: i32,
    t0: i32,
    g0: f32,
    minperiod: i32,
    prev_period: i32,
    prev_gain: f32,
    fma: bool,
) -> f32 {
    let cont = if (t1 - prev_period).abs() <= 1 {
        prev_gain
    } else if (t1 - prev_period).abs() <= 2 && 5 * k * k < t0 {
        0.5f32 * prev_gain
    } else {
        0.0
    };
    let mut thresh = crate::arch::mathops::max32(0.3f32, crate::arch::mathops::madd(0.7f32, g0, -cont, fma));
    if t1 < 3 * minperiod {
        thresh = crate::arch::mathops::max32(0.4f32, crate::arch::mathops::madd(0.85f32, g0, -cont, fma));
    } else if t1 < 2 * minperiod {
        thresh = crate::arch::mathops::max32(0.5f32, 0.9f32 * g0 - cont);
    }
    thresh
}

/// Index of the last candidate `(k, t1, t1b)` whose gain exceeds `thresh(k, t1)` (`cands.len()` if
/// none does), from dot products in lanes (`arch::bound`). `None` when one is too close to call.
fn last_passing(
    x: &[f32],
    base: usize,
    n: usize,
    xx: f32,
    yy_lookup: &[f32],
    cands: &[(i32, i32, i32)],
    thresh: impl Fn(i32, i32) -> f32,
) -> Option<usize> {
    use crate::arch::bound;
    let xs = &x[base..base + n];
    // The energy of any window is at most that of the buffer; `yy_lookup` drifts from the true
    // one by a rounding of that size per step.
    let total = bound::dot(&x[..base + n], &x[..base + n]);
    if !(1e-3..1e30).contains(&total) {
        return None;
    }
    for (c, &(k, t1, t1b)) in cands.iter().enumerate().rev() {
        let (a, b) = (base - t1 as usize, base - t1b as usize);
        let xy = 0.5f32 * (bound::dot(xs, &x[a..a + n]) + bound::dot(xs, &x[b..b + n]));
        let (y1, y2) = (yy_lookup[t1 as usize], yy_lookup[t1b as usize]);
        let yy = 0.5f32 * (y1 + y2);
        let g1 = compute_pitch_gain(xy, xx, yy);
        let window = crate::arch::mathops::max32(y1, y2) + bound::REL * total;
        let err = bound::REL_1K * compute_pitch_gain((xx * window).sqrt(), xx, yy);
        if bound::greater(g1, thresh(k, t1), 1.1f32 * err + 1e-6f32)? {
            return Some(c);
        }
    }
    Some(cands.len())
}

/// `remove_doubling`: `x` is the 24 kHz buffer, indices relative to `x[maxperiod/2]`.
pub fn remove_doubling(
    x: &[f32],
    maxperiod: i32,
    minperiod: i32,
    n: i32,
    t0_: &mut i32,
    prev_period: i32,
    prev_gain: f32,
) -> f32 {
    let fma = crate::arch::stock_x86::arm_fma();
    let minperiod0 = minperiod;
    let maxperiod = maxperiod / 2;
    let minperiod = minperiod / 2;
    *t0_ /= 2;
    let prev_period = prev_period / 2;
    let n = n / 2;
    let base = maxperiod as isize;
    let (base, nn) = (base as usize, n as usize);
    let at = |i: isize| x[(base as isize + i) as usize];
    if *t0_ >= maxperiod {
        *t0_ = maxperiod - 1;
    }
    let mut t = *t0_;
    let t0 = *t0_;
    let mut yy_lookup = Buf::new(maxperiod as usize + 1);
    let (mut xx, mut xy) = (0.0f32, 0.0f32);
    {
        let xs = &x[base..base + nn];
        let ys = &x[base - t0 as usize..base - t0 as usize + nn];
        if stock() {
            (xx, xy) = crate::arch::mathops::dual_inner_prod(xs, xs, ys);
        } else {
            for i in 0..nn {
                xx += xs[i] * xs[i];
                xy += xs[i] * ys[i];
            }
        }
    }
    yy_lookup[0] = xx;
    let mut yy = xx;
    for i in 1..=maxperiod as isize {
        yy = if fma {
            // clang (arm64): fma(-b, b, fma(a, a, yy))
            (-at(n as isize - i)).mul_add(at(n as isize - i), at(-i).mul_add(at(-i), yy))
        } else {
            yy + at(-i) * at(-i) - at(n as isize - i) * at(n as isize - i)
        };
        yy_lookup[i as usize] = crate::arch::mathops::max32(0.0, yy);
    }
    yy = yy_lookup[t0 as usize];
    let mut best_xy = xy;
    let mut best_yy = yy;
    let g0 = compute_pitch_gain(xy, xx, yy);
    let mut g = g0;
    // The dot products of all subharmonic candidates are independent of the
    // selection below; computing them together keeps several accumulation
    // chains in flight (each one is still a sequential sum).
    let mut cands = [(0i32, 0i32, 0i32); 14];
    let mut ncand = 0;
    for k in 2..=15i32 {
        let t1 = (2 * t0 + k) / (2 * k);
        if t1 < minperiod {
            break;
        }
        let t1b = if k == 2 {
            if t1 + t0 > maxperiod {
                t0
            } else {
                t0 + t1
            }
        } else {
            (2 * SECOND_CHECK[k as usize] * t0 + k) / (2 * k)
        };
        cands[ncand] = (k, t1, t1b);
        ncand += 1;
    }
    let mut lags = [0usize; 32];
    for (c, &(_, t1, t1b)) in cands[..ncand].iter().enumerate() {
        lags[2 * c] = t1 as usize;
        lags[2 * c + 1] = t1b as usize;
    }
    // Which candidates pass depends on their gains only up to a comparison: lane sums decide most
    // of them, and only the last one to pass needs its exact values.
    let decided = if crate::arch::bound::enabled_long() && nn <= 1024 {
        last_passing(x, base, nn, xx, &yy_lookup, &cands[..ncand], |k, t1| {
            doubling_threshold(k, t1, t0, g0, minperiod, prev_period, prev_gain, fma)
        })
    } else {
        None
    };
    let first = decided.unwrap_or(0);
    let cands = &cands[first..if decided.is_some() { (first + 1).min(ncand) } else { ncand }];
    let ncand = cands.len();
    let lags = &lags[2 * first..];
    let mut dots = [0.0f32; 32];
    let mut off = 0;
    while off < 2 * ncand {
        let mut l8 = [0usize; 8];
        let m = lags.len().min(off + 8) - off;
        l8[..m].copy_from_slice(&lags[off..off + m]);
        let d = if stock() {
            // dual_inner_prod_sse(x, x - T1, x - T1b) per candidate
            let xs = &x[base..base + nn];
            let mut d = [0.0f32; 8];
            for c in 0..4 {
                let (a, b) = (l8[2 * c], l8[2 * c + 1]);
                (d[2 * c], d[2 * c + 1]) =
                    crate::arch::mathops::dual_inner_prod(xs, &x[base - a..base - a + nn], &x[base - b..base - b + nn]);
            }
            d
        } else {
            dots8(x, base, nn, l8)
        };
        dots[off..off + 8].copy_from_slice(&d);
        off += 8;
    }
    for (c, &(k, t1, t1b)) in cands.iter().enumerate() {
        let (xy1, xy2) = (dots[2 * c], dots[2 * c + 1]);
        let xy = 0.5f32 * (xy1 + xy2);
        let yy = 0.5f32 * (yy_lookup[t1 as usize] + yy_lookup[t1b as usize]);
        let g1 = compute_pitch_gain(xy, xx, yy);
        let thresh = doubling_threshold(k, t1, t0, g0, minperiod, prev_period, prev_gain, fma);
        if g1 > thresh {
            best_xy = xy;
            best_yy = yy;
            t = t1;
            g = g1;
        }
    }
    best_xy = crate::arch::mathops::max32(0.0, best_xy);
    let mut pg = if best_yy <= best_xy { 1.0f32 } else { best_xy / (best_yy + 1.0f32) };
    let xcorr: [f32; 3];
    {
        let xs = &x[base..base + nn];
        let (y0, y1, y2) = (
            &x[base + 1 - t as usize..base + 1 - t as usize + nn],
            &x[base - t as usize..base - t as usize + nn],
            &x[base - t as usize - 1..base - t as usize - 1 + nn],
        );
        if stock() {
            xcorr = [inner_prod(xs, y0, nn), inner_prod(xs, y1, nn), inner_prod(xs, y2, nn)];
        } else {
            let (mut s0, mut s1, mut s2) = (0.0f32, 0.0f32, 0.0f32);
            for i in 0..nn {
                s0 += xs[i] * y0[i];
                s1 += xs[i] * y1[i];
                s2 += xs[i] * y2[i];
            }
            xcorr = [s0, s1, s2];
        }
    }
    let offset = if (xcorr[2] - xcorr[0]) > 0.7f32 * (xcorr[1] - xcorr[0]) {
        1
    } else if (xcorr[0] - xcorr[2]) > 0.7f32 * (xcorr[1] - xcorr[2]) {
        -1
    } else {
        0
    };
    if pg > g {
        pg = g;
    }
    *t0_ = 2 * t + offset;
    if *t0_ < minperiod0 {
        *t0_ = minperiod0;
    }
    pg
}

/// NEON `celt_fir5` blocks: 4 outputs per step, scalar sum order per lane.
#[cfg(target_arch = "aarch64")]
fn fir5_neon(src: &[f32; 1029], x: &mut [f32], num: &[f32; 5], n: usize) -> usize {
    use std::arch::aarch64::*;
    assert!(n + 5 <= src.len() && n <= x.len());
    // SAFETY: NEON is baseline; reads src[i..i + 9] with i + 4 <= n, writes x[i..i + 4].
    unsafe {
        let k: [float32x4_t; 5] = std::array::from_fn(|j| vdupq_n_f32(num[j]));
        let p = src.as_ptr();
        let mut i = 0;
        while i + 4 <= n {
            let mut sum = vld1q_f32(p.add(i + 5));
            for (j, kj) in k.iter().enumerate() {
                sum = vaddq_f32(sum, vmulq_f32(*kj, vld1q_f32(p.add(i + 4 - j))));
            }
            vst1q_f32(x.as_mut_ptr().add(i), sum);
            i += 4;
        }
        i
    }
}

/// NEON `pitch_downsample` inner loop (factor 2), from `i = 1`; returns the first index left.
#[cfg(target_arch = "aarch64")]
fn downsample2_neon(x: &[f32], x_lp: &mut [f32], len: usize, accumulate: bool) -> usize {
    use std::arch::aarch64::*;
    assert!(len <= x_lp.len());
    // SAFETY: NEON is baseline; reads x[2i - 1 ..= 2i + 8] (checked), writes x_lp[i..i + 4].
    unsafe {
        let q = vdupq_n_f32(0.25);
        let h = vdupq_n_f32(0.5);
        let mut i = 1;
        while i + 4 <= len && 2 * i + 9 <= x.len() {
            let p = x.as_ptr().add(2 * i - 1);
            let float32x4x2_t(prev, mid) = vld2q_f32(p); // x[2(i+l) - 1], x[2(i+l)]
            let float32x4x2_t(nxt, _) = vld2q_f32(p.add(2)); // x[2(i+l) + 1]
            let v = vaddq_f32(vaddq_f32(vmulq_f32(q, prev), vmulq_f32(q, nxt)), vmulq_f32(h, mid));
            let o = x_lp.as_mut_ptr().add(i);
            vst1q_f32(o, if accumulate { vaddq_f32(vld1q_f32(o), v) } else { v });
            i += 4;
        }
        i
    }
}

/// NEON counterpart of `best_pitch_scan_avx2`: 4 lags per test, the exact
/// scalar step from the first lane that could change the best two onwards.
#[cfg(target_arch = "aarch64")]
fn best_pitch_scan_neon(xcorr: &[f32], syys: &[f32]) -> [usize; 2] {
    use std::arch::aarch64::*;
    let n = xcorr.len().min(syys.len());
    let mut st = BestPitch::new();
    let mut i = 0;
    // SAFETY: NEON is baseline; i + 4 <= n bounds both loads.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let scale = vdupq_n_f32(1e-12f32);
        while i + 4 <= n {
            let x = vld1q_f32(xcorr.as_ptr().add(i));
            let s = vld1q_f32(syys.as_ptr().add(i));
            let xc = vmulq_f32(x, scale);
            let num = vmulq_f32(xc, xc);
            let lhs = vmulq_f32(num, vdupq_n_f32(st.best_den[1]));
            let rhs = vmulq_f32(vdupq_n_f32(st.best_num[1]), s);
            let hit = vandq_u32(vcgtq_f32(x, zero), vcgtq_f32(lhs, rhs));
            if vmaxvq_u32(hit) != 0 {
                let mut m = [0u32; 4];
                vst1q_u32(m.as_mut_ptr(), hit);
                let first = m.iter().position(|&v| v != 0).unwrap();
                for j in i + first..i + 4 {
                    st.step(xcorr[j], syys[j], j);
                }
            }
            i += 4;
        }
    }
    for j in i..n {
        st.step(xcorr[j], syys[j], j);
    }
    st.best_pitch
}

#[cfg(test)]
mod simd_tests {
    use super::*;

    fn find_best_pitch_ref(xcorr: &[f32], y: &[f32], len: usize, max_pitch: usize) -> [usize; 2] {
        let mut syy = 1.0f32;
        let mut best_num = [-1.0f32, -1.0f32];
        let mut best_den = [0.0f32, 0.0f32];
        let mut best_pitch = [0usize, 1usize];
        for j in 0..len {
            syy += y[j] * y[j];
        }
        for i in 0..max_pitch {
            if xcorr[i] > 0.0 {
                let xcorr16 = xcorr[i] * 1e-12f32;
                let num = xcorr16 * xcorr16;
                if num * best_den[1] > best_num[1] * syy {
                    if num * best_den[0] > best_num[0] * syy {
                        best_num[1] = best_num[0];
                        best_den[1] = best_den[0];
                        best_pitch[1] = best_pitch[0];
                        best_num[0] = num;
                        best_den[0] = syy;
                        best_pitch[0] = i;
                    } else {
                        best_num[1] = num;
                        best_den[1] = syy;
                        best_pitch[1] = i;
                    }
                }
            }
            syy += y[i + len] * y[i + len] - y[i] * y[i];
            syy = crate::arch::mathops::max32(1.0, syy);
        }
        best_pitch
    }

    #[test]
    fn find_best_pitch_matches_scalar() {
        let mut seed = 7u32;
        for &(len, max_pitch) in &[(1usize, 1usize), (16, 7), (64, 15), (128, 245), (240, 245), (480, 490), (100, 1000)]
        {
            for trial in 0..300 {
                let amp = [1.0f32, 1e3, 1e6, 1e-3][trial % 4];
                let y: Vec<f32> = (0..len + max_pitch).map(|_| lcg(&mut seed) * amp).collect();
                let mut xc: Vec<f32> = (0..max_pitch).map(|_| lcg(&mut seed) * amp * amp * len as f32).collect();
                match trial % 5 {
                    // sparse, as in the second pitch_search call
                    1 => xc.iter_mut().enumerate().for_each(|(i, v)| {
                        if i % 37 > 4 {
                            *v = 0.0
                        }
                    }),
                    // ties and repeats
                    2 => xc.iter_mut().for_each(|v| *v = (*v * 4.0).round() / 4.0),
                    3 => xc.iter_mut().for_each(|v| {
                        if *v < 0.0 {
                            *v = -1.0
                        }
                    }),
                    // energy falls off a cliff: syy hits the 1.0 clamp
                    4 => {
                        let mut y2 = y.clone();
                        y2[len..].iter_mut().for_each(|v| *v = 0.0);
                        assert_eq!(
                            find_best_pitch(&xc, &y2, len, max_pitch),
                            find_best_pitch_ref(&xc, &y2, len, max_pitch),
                            "clamp: len {len} max_pitch {max_pitch} trial {trial}"
                        );
                    }
                    _ => {}
                }
                assert_eq!(
                    find_best_pitch(&xc, &y, len, max_pitch),
                    find_best_pitch_ref(&xc, &y, len, max_pitch),
                    "len {len} max_pitch {max_pitch} trial {trial}"
                );
            }
        }
    }

    /// `pitch_search` and `remove_doubling` decide the same from bounded and from serial sums:
    /// noise, near-periodic signals (many lags almost tied), quiet and silent stretches, NaN.
    #[test]
    fn bounded_decisions_match_serial() {
        use crate::arch::bound;
        let (n, maxp, minp) = (960usize, 1024usize, 15i32);
        let mut seed = 77u32;
        let (mut coarse, mut decided) = (0, 0);
        for trial in 0..600usize {
            let period = 20 + trial % 300;
            let noise = [0.0f32, 1e-7, 1e-5, 1e-3, 0.1, 10.0][trial % 6];
            let amp = [1.0f32, 3e4, 1e-3, 300.0][trial / 6 % 4];
            let mut shape: Vec<f32> = (0..period).map(|_| lcg(&mut seed)).collect();
            if trial % 5 == 0 {
                shape.fill(0.25);
            }
            let mut buf: Vec<f32> = (0..(n + maxp) / 2 + 2)
                .map(|i| amp * (shape[i % period] + noise * lcg(&mut seed)))
                .collect();
            match trial % 25 {
                7 => buf[..600].fill(0.0),
                8 => buf[600..].fill(0.0),
                9 => buf.fill(0.0),
                10 => buf[300] = f32::NAN,
                11 => buf[700] = 1e25,
                12 => buf[..500].iter_mut().for_each(|v| *v *= 1e-4),
                _ => {}
            }
            let run = || {
                let p = pitch_search(&buf[maxp / 2..], &buf, n, maxp - 3 * minp as usize);
                let mut t = (maxp as i32 - p).clamp(minp, maxp as i32 - 2);
                let g = remove_doubling(&buf, maxp as i32, minp, n as i32, &mut t, 100 + trial as i32, 0.4);
                (p, t, g.to_bits())
            };
            assert_eq!(run(), bound::without(run), "trial {trial}");
            #[cfg(target_arch = "aarch64")]
            {
                use crate::arch::stock_x86::{KernelMode, ModeGuard};
                let _stock = ModeGuard::new(KernelMode::Stock);
                assert_eq!(run(), bound::without(run), "stock arm64, trial {trial}");
            }
            let half: Vec<f32> = buf.iter().step_by(2).copied().collect();
            coarse += coarse_best(&half[maxp / 4..][..n / 4], &half, 240).is_some() as u32;
            decided += (trial % 25 != 9) as u32;
        }
        // the fast path has to be the one tested
        assert!(!bound::has_xcorr(240) || coarse > decided / 4, "{coarse} of {decided}");
    }

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
    }

    fn fir5_ref(x: &mut [f32], num: &[f32; 5], n: usize) {
        let (mut mem0, mut mem1, mut mem2, mut mem3, mut mem4) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let mut sum = x[i];
            sum += num[0] * mem0;
            sum += num[1] * mem1;
            sum += num[2] * mem2;
            sum += num[3] * mem3;
            sum += num[4] * mem4;
            mem4 = mem3;
            mem3 = mem2;
            mem2 = mem1;
            mem1 = mem0;
            mem0 = x[i];
            x[i] = sum;
        }
    }

    #[test]
    fn fir5_matches_scalar() {
        let mut seed = 13u32;
        for n in [1usize, 15, 16, 17, 23, 512, 991, 992, 1024] {
            for _ in 0..50 {
                let num: [f32; 5] = std::array::from_fn(|_| lcg(&mut seed) * 2.0);
                let x0: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 6e4).collect();
                let (mut a, mut b) = (x0.clone(), x0.clone());
                celt_fir5(&mut a, &num, n);
                fir5_ref(&mut b, &num, n);
                assert_eq!(
                    a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "n {n}"
                );
            }
        }
    }

    /// `pitch_downsample` (both channel counts) against the plain scalar loops.
    #[test]
    fn downsample_matches_scalar() {
        let mut seed = 17u32;
        for len in [8usize, 9, 100, 992] {
            for c in [1usize, 2] {
                let chans: Vec<Vec<f32>> =
                    (0..c).map(|_| (0..2 * len).map(|_| lcg(&mut seed) * 3e4).collect()).collect();
                let refs: Vec<&[f32]> = chans.iter().map(|v| &v[..]).collect();
                let mut got = vec![0.0f32; len];
                pitch_downsample(&refs, &mut got, len);
                // reference: the scalar first stage, then the same LPC/FIR tail
                let mut want = vec![0.0f32; len];
                for (ci, x) in refs.iter().enumerate() {
                    for i in 1..len {
                        let v = 0.25f32 * x[2 * i - 1] + 0.25f32 * x[2 * i + 1] + 0.5f32 * x[2 * i];
                        if ci == 0 {
                            want[i] = v
                        } else {
                            want[i] += v
                        }
                    }
                    let v0 = 0.25f32 * x[1] + 0.5f32 * x[0];
                    if ci == 0 {
                        want[0] = v0
                    } else {
                        want[0] += v0
                    }
                }
                let mut ac = [0.0f32; 5];
                celt_autocorr4(&want, &mut ac, len);
                ac[0] *= 1.0001f32;
                for i in 1..=4 {
                    ac[i] -= ac[i] * (0.008f32 * i as f32) * (0.008f32 * i as f32);
                }
                let mut lpc = [0.0f32; 4];
                celt_lpc4(&mut lpc, &ac);
                let mut tmp = 1.0f32;
                for l in lpc.iter_mut() {
                    tmp *= 0.9f32;
                    *l *= tmp;
                }
                let lpc2 = [
                    lpc[0] + 0.8f32,
                    lpc[1] + 0.8f32 * lpc[0],
                    lpc[2] + 0.8f32 * lpc[1],
                    lpc[3] + 0.8f32 * lpc[2],
                    0.8f32 * lpc[3],
                ];
                fir5_ref(&mut want, &lpc2, len);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "len {len} c {c}"
                );
            }
        }
    }
}

#[cfg(test)]
mod dots8_tests {
    /// `dots8` (NEON where available) against the scalar loop, lengths around the 4-sample blocks.
    #[test]
    fn dots8_matches_scalar() {
        let mut seed = 5u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let x: Vec<f32> = (0..2000).map(|_| (rnd() >> 8) as f32 / (1 << 24) as f32 * 2e4 - 1e4).collect();
        for trial in 0..400 {
            let n = [1usize, 3, 4, 5, 7, 8, 9, 63, 64, 65, 240, 477][trial % 12];
            let lags: [usize; 8] = std::array::from_fn(|_| 1 + (rnd() as usize) % 700);
            let base = 720 + (rnd() as usize) % 500;
            let a = super::dots8(&x, base, n, lags);
            let b = super::dots8_scalar(&x, base, n, lags);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "n {n} lags {lags:?}");
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod stock_downsample_tests {
    /// The NEON 2:1 filter and 5-tap FIR of stock arm64 mode against their scalar fused loops.
    #[test]
    fn neon_downsample_and_fir5_match_scalar() {
        let mut seed = 77u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 * 6e3 - 3e3
        };
        for len in [8usize, 9, 10, 11, 12, 33, 120, 240, 497, 992] {
            let x: Vec<f32> = (0..2 * len).map(|_| rnd()).collect();
            for add in [false, true] {
                let base: Vec<f32> = (0..len).map(|_| rnd()).collect();
                let mut got = base.clone();
                let first = super::downsample2_fma_neon(&x, &mut got, len, add);
                let mut want = base.clone();
                for i in 1..first {
                    let v = 0.5f32.mul_add(x[2 * i], 0.25f32.mul_add(x[2 * i - 1], 0.25f32 * x[2 * i + 1]));
                    want[i] = if add { want[i] + v } else { v };
                }
                assert_eq!(got.map_bits(), want.map_bits(), "down len {len} add {add}");
            }
            let num = [0.93f32, 0.31, -0.2, 0.07, -0.03];
            let mut got: Vec<f32> = (0..len).map(|_| rnd()).collect();
            let orig = got.clone();
            let (done, mem) = super::fir5_fma_neon(&mut got, &num);
            let (mut m0, mut m1, mut m2, mut m3, mut m4) = (0.0f32, 0.0, 0.0, 0.0, 0.0);
            let mut want = orig.clone();
            for (i, v) in want.iter_mut().enumerate() {
                if i == done {
                    assert_eq!(mem.map(f32::to_bits), [m0, m1, m2, m3, m4].map(f32::to_bits), "mem len {len}");
                }
                let xi = *v;
                let mut sum = num[0].mul_add(m0, xi);
                sum = num[1].mul_add(m1, sum);
                sum = num[2].mul_add(m2, sum);
                sum = num[3].mul_add(m3, sum);
                sum = num[4].mul_add(m4, sum);
                (m4, m3, m2, m1, m0) = (m3, m2, m1, m0, xi);
                *v = sum;
            }
            assert_eq!(got[..done].map_bits(), want[..done].map_bits(), "fir len {len}");
        }
    }

    trait MapBits {
        fn map_bits(&self) -> Vec<u32>;
    }
    impl MapBits for [f32] {
        fn map_bits(&self) -> Vec<u32> {
            self.iter().map(|v| v.to_bits()).collect()
        }
    }
    impl MapBits for Vec<f32> {
        fn map_bits(&self) -> Vec<u32> {
            self.as_slice().map_bits()
        }
    }
}
