//! AVX2 kiss-FFT butterflies, bit-identical to the scalar ones in `mdct.rs`.
//!
//! Each vector lane performs exactly the float operations of the scalar code
//! for one element (same operands, same order, no FMA), so results match bit
//! for bit. Complex numbers stay interleaved (re, im); a complex multiply uses
//! duplicated twiddles and `addsub`, which computes the same two products and
//! the same add/sub per component as `C_MUL`.

#![allow(clippy::missing_safety_doc)]

use std::arch::x86_64::*;
use std::sync::OnceLock;

use crate::mdct::Cpx;
use crate::modes::{TWIDDLE_IM, TWIDDLE_RE};

/// Duplicated twiddles for one (stage, power) pair: re/im repeated for both
/// lanes of a complex, `2 * m` floats each.
#[derive(Default)]
pub struct Tw {
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Tw {
    fn new(m: usize, step: usize) -> Tw {
        let mut re = Vec::with_capacity(2 * m);
        let mut im = Vec::with_capacity(2 * m);
        for j in 0..m {
            let k = j * step;
            re.extend_from_slice(&[TWIDDLE_RE[k], TWIDDLE_RE[k]]);
            im.extend_from_slice(&[TWIDDLE_IM[k], TWIDDLE_IM[k]]);
        }
        Tw { re, im }
    }
}

/// Twiddle tables for every (fstride, m) radix-3/4/5 stage used by the four
/// CELT FFT sizes, keyed by (radix, fstride, m).
pub struct Plans {
    stages: Vec<((usize, usize, usize), Vec<Tw>)>,
}

impl Plans {
    fn get(&self, key: (usize, usize, usize)) -> &[Tw] {
        &self
            .stages
            .iter()
            .find(|(k, _)| *k == key)
            .expect("fft plan")
            .1
    }
}

pub fn plans() -> &'static Plans {
    static P: OnceLock<Plans> = OnceLock::new();
    P.get_or_init(|| {
        let mut stages = Vec::new();
        // (radix, fstride (already shifted), m) for nfft = 480, 240, 120, 60.
        let list: &[(usize, usize, usize)] = &[
            (4, 15, 8),
            (3, 5, 32),
            (5, 1, 96),
            (4, 30, 4),
            (3, 10, 16),
            (5, 2, 48),
            (3, 20, 8),
            (5, 4, 24),
            (3, 40, 4),
            (5, 8, 12),
        ];
        for &(p, fstride, m) in list {
            let tws = (1..p).map(|k| Tw::new(m, k * fstride)).collect();
            stages.push(((p, fstride, m), tws));
        }
        Plans { stages }
    })
}

pub fn available() -> bool {
    static A: OnceLock<bool> = OnceLock::new();
    *A.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::env::var_os("OXOPUS_NO_SIMD").is_none()
    })
}

#[inline(always)]
unsafe fn ld(p: *const Cpx) -> __m256 {
    _mm256_loadu_ps(p as *const f32)
}
#[inline(always)]
unsafe fn st(p: *mut Cpx, v: __m256) {
    _mm256_storeu_ps(p as *mut f32, v)
}
/// (r, i) -> (i, r) per complex.
#[inline(always)]
unsafe fn swap(v: __m256) -> __m256 {
    _mm256_permute_ps(v, 0b10_11_00_01)
}
/// Negates the imaginary lanes.
#[inline(always)]
unsafe fn negodd(v: __m256) -> __m256 {
    _mm256_xor_ps(
        v,
        _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0),
    )
}
/// a * b for 4 complexes, b given as duplicated re/im (same ops as C_MUL).
#[inline(always)]
unsafe fn cmul(a: __m256, br: __m256, bi: __m256) -> __m256 {
    _mm256_addsub_ps(_mm256_mul_ps(a, br), _mm256_mul_ps(swap(a), bi))
}
#[inline(always)]
unsafe fn twl(t: &Tw, j: usize) -> (__m256, __m256) {
    (
        _mm256_loadu_ps(t.re.as_ptr().add(2 * j)),
        _mm256_loadu_ps(t.im.as_ptr().add(2 * j)),
    )
}

/// Per 128-bit lane: [a0 a1 b0 b1].
#[inline(always)]
unsafe fn movelh(a: __m256, b: __m256) -> __m256 {
    _mm256_shuffle_ps(a, b, 0x44)
}
/// Per 128-bit lane: [a2 a3 a2 a3].
#[inline(always)]
unsafe fn movehl(a: __m256) -> __m256 {
    _mm256_shuffle_ps(a, a, 0xEE)
}

/// Radix-4, m == 1: one group of 4 complexes per 256-bit register, two groups per step.
#[target_feature(enable = "avx2")]
pub unsafe fn bfly4_m1(f: &mut [Cpx], n: usize) -> usize {
    let p = f.as_mut_ptr();
    let mut g = 0;
    while g + 2 <= n {
        let g0 = ld(p.add(4 * g));
        let g1 = ld(p.add(4 * g + 4));
        let lo = _mm256_permute2f128_ps(g0, g1, 0x20); // [F0 F1 | F0' F1']
        let hi = _mm256_permute2f128_ps(g0, g1, 0x31); // [F2 F3 | F2' F3']
        let a = _mm256_add_ps(lo, hi); // [F0+F2, F1+F3]
        let b = _mm256_sub_ps(lo, hi); // [s0, s1b]
        let ax = movelh(a, a);
        let as_ = movehl(a);
        let pp = _mm256_add_ps(ax, as_);
        let mm = _mm256_sub_ps(ax, as_);
        let bx = movelh(b, b);
        let bs = swap(movehl(b));
        let f1 = _mm256_add_ps(bx, negodd(bs));
        let f3 = _mm256_addsub_ps(bx, bs);
        let outlo = movelh(pp, f1);
        let outhi = movelh(mm, f3);
        st(p.add(4 * g), _mm256_permute2f128_ps(outlo, outhi, 0x20));
        st(p.add(4 * g + 4), _mm256_permute2f128_ps(outlo, outhi, 0x31));
        g += 2;
    }
    g
}

/// Radix-2 with m == 4: a = F[0..4], b = F[4..8].
#[target_feature(enable = "avx2")]
pub unsafe fn bfly2(f: &mut [Cpx], n: usize) {
    let p = f.as_mut_ptr();
    let tw = _mm256_set1_ps(0.7071067812f32);
    for g in 0..n {
        let a = ld(p.add(8 * g));
        let b = ld(p.add(8 * g + 4));
        let s = swap(b);
        let q = _mm256_mul_ps(_mm256_add_ps(b, negodd(s)), tw);
        let r = _mm256_mul_ps(negodd(_mm256_addsub_ps(s, b)), tw);
        let ns = negodd(s);
        let mut t = _mm256_blend_ps(b, q, 0b0000_1100);
        t = _mm256_blend_ps(t, ns, 0b0011_0000);
        t = _mm256_blend_ps(t, r, 0b1100_0000);
        st(p.add(8 * g + 4), _mm256_sub_ps(a, t));
        st(p.add(8 * g), _mm256_add_ps(a, t));
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn bfly4(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    let tws = plans().get((4, fstride, m));
    let p = f.as_mut_ptr();
    for i in 0..n {
        let base = p.add(i * mm);
        let mut j = 0;
        while j < m {
            let o = base.add(j);
            let (r1, i1) = twl(&tws[0], j);
            let (r2, i2) = twl(&tws[1], j);
            let (r3, i3) = twl(&tws[2], j);
            let f0 = ld(o);
            let s0 = cmul(ld(o.add(m)), r1, i1);
            let s1 = cmul(ld(o.add(2 * m)), r2, i2);
            let s2 = cmul(ld(o.add(3 * m)), r3, i3);
            let s5 = _mm256_sub_ps(f0, s1);
            let f0 = _mm256_add_ps(f0, s1);
            let s3 = _mm256_add_ps(s0, s2);
            let s4 = _mm256_sub_ps(s0, s2);
            st(o.add(2 * m), _mm256_sub_ps(f0, s3));
            st(o, _mm256_add_ps(f0, s3));
            let s4s = swap(s4);
            st(o.add(m), _mm256_add_ps(s5, negodd(s4s)));
            st(o.add(3 * m), _mm256_addsub_ps(s5, s4s));
            j += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn bfly3(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    let tws = plans().get((3, fstride, m));
    let epi3 = _mm256_set1_ps(TWIDDLE_IM[fstride * m]);
    let half = _mm256_set1_ps(0.5f32);
    let p = f.as_mut_ptr();
    for i in 0..n {
        let base = p.add(i * mm);
        let mut j = 0;
        while j < m {
            let o = base.add(j);
            let (r1, i1) = twl(&tws[0], j);
            let (r2, i2) = twl(&tws[1], j);
            let f0 = ld(o);
            let s1 = cmul(ld(o.add(m)), r1, i1);
            let s2 = cmul(ld(o.add(2 * m)), r2, i2);
            let s3 = _mm256_add_ps(s1, s2);
            let s0 = _mm256_mul_ps(_mm256_sub_ps(s1, s2), epi3);
            let fm = _mm256_sub_ps(f0, _mm256_mul_ps(s3, half));
            st(o, _mm256_add_ps(f0, s3));
            let s0s = swap(s0);
            st(o.add(2 * m), _mm256_add_ps(fm, negodd(s0s)));
            st(o.add(m), _mm256_addsub_ps(fm, s0s));
            j += 4;
        }
    }
}

#[target_feature(enable = "avx2")]
pub unsafe fn bfly5(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    let tws = plans().get((5, fstride, m));
    let yar = _mm256_set1_ps(TWIDDLE_RE[fstride * m]);
    let yai = _mm256_set1_ps(TWIDDLE_IM[fstride * m]);
    let ybr = _mm256_set1_ps(TWIDDLE_RE[fstride * 2 * m]);
    let ybi = _mm256_set1_ps(TWIDDLE_IM[fstride * 2 * m]);
    let p = f.as_mut_ptr();
    for i in 0..n {
        let base = p.add(i * mm);
        let mut u = 0;
        while u < m {
            let o = base.add(u);
            let (r1, i1) = twl(&tws[0], u);
            let (r2, i2) = twl(&tws[1], u);
            let (r3, i3) = twl(&tws[2], u);
            let (r4, i4) = twl(&tws[3], u);
            let s0 = ld(o);
            let s1 = cmul(ld(o.add(m)), r1, i1);
            let s2 = cmul(ld(o.add(2 * m)), r2, i2);
            let s3 = cmul(ld(o.add(3 * m)), r3, i3);
            let s4 = cmul(ld(o.add(4 * m)), r4, i4);
            let s7 = _mm256_add_ps(s1, s4);
            let s10 = _mm256_sub_ps(s1, s4);
            let s8 = _mm256_add_ps(s2, s3);
            let s9 = _mm256_sub_ps(s2, s3);
            st(o, _mm256_add_ps(s0, _mm256_add_ps(s7, s8)));
            let s5 = _mm256_add_ps(
                s0,
                _mm256_add_ps(_mm256_mul_ps(s7, yar), _mm256_mul_ps(s8, ybr)),
            );
            let t = _mm256_add_ps(_mm256_mul_ps(s10, yai), _mm256_mul_ps(s9, ybi));
            let s6 = negodd(swap(t));
            st(o.add(m), _mm256_sub_ps(s5, s6));
            st(o.add(4 * m), _mm256_add_ps(s5, s6));
            let s11 = _mm256_add_ps(
                s0,
                _mm256_add_ps(_mm256_mul_ps(s7, ybr), _mm256_mul_ps(s8, yar)),
            );
            let uu = _mm256_sub_ps(_mm256_mul_ps(s9, yai), _mm256_mul_ps(s10, ybi));
            let s12 = negodd(swap(uu));
            st(o.add(2 * m), _mm256_add_ps(s11, s12));
            st(o.add(3 * m), _mm256_sub_ps(s11, s12));
            u += 4;
        }
    }
}

/// Deinterleaves 8 (even, odd) pairs starting at `p` into (evens, odds),
/// lanes in ascending pair order.
#[inline(always)]
unsafe fn deint(p: *const f32) -> (__m256, __m256) {
    let a = _mm256_loadu_ps(p);
    let b = _mm256_loadu_ps(p.add(8));
    let e = _mm256_shuffle_ps(a, b, 0x88);
    let o = _mm256_shuffle_ps(a, b, 0xDD);
    let fix = |v: __m256| _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xD8));
    (fix(e), fix(o))
}

/// Inverse of `deint`: interleaves (evens, odds) into 16 floats at `p`.
#[inline(always)]
unsafe fn interleave_store(p: *mut f32, e: __m256, o: __m256) {
    let lo = _mm256_unpacklo_ps(e, o); // pairs 0,1 | 4,5
    let hi = _mm256_unpackhi_ps(e, o); // pairs 2,3 | 6,7
    _mm256_storeu_ps(p, _mm256_permute2f128_ps(lo, hi, 0x20));
    _mm256_storeu_ps(p.add(8), _mm256_permute2f128_ps(lo, hi, 0x31));
}

#[inline(always)]
unsafe fn reverse8(v: __m256) -> __m256 {
    _mm256_permutevar8x32_ps(v, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0))
}

/// MDCT pre-rotation with bit-reversed stores; returns how many of the n4
/// iterations were done (the caller finishes the rest in scalar code).
#[target_feature(enable = "avx2")]
pub unsafe fn mdct_pre_rotate(
    input: &[f32],
    in_off: usize,
    stride: usize,
    trig: &[f32],
    bitrev: &[i16],
    yp: &mut [f32],
    n2: usize,
    n4: usize,
) -> usize {
    let inp = input.as_ptr().add(in_off);
    let y = yp.as_mut_ptr();
    let s = stride as i32;
    let step1 = _mm256_setr_epi32(0, 2 * s, 4 * s, 6 * s, 8 * s, 10 * s, 12 * s, 14 * s);
    let mut i = 0;
    while i + 8 <= n4 {
        let b1 = (2 * stride * i) as i32;
        let b2 = (stride * (n2 - 1)) as i32 - b1;
        let x1 = _mm256_i32gather_ps::<4>(inp, _mm256_add_epi32(_mm256_set1_epi32(b1), step1));
        let x2 = _mm256_i32gather_ps::<4>(inp, _mm256_sub_epi32(_mm256_set1_epi32(b2), step1));
        let (t0, t1) = deint(trig.as_ptr().add(2 * i));
        let yr = _mm256_add_ps(_mm256_mul_ps(x2, t1), _mm256_mul_ps(x1, t0));
        let yi = _mm256_sub_ps(_mm256_mul_ps(x1, t1), _mm256_mul_ps(x2, t0));
        let lo = _mm256_unpacklo_ps(yi, yr);
        let hi = _mm256_unpackhi_ps(yi, yr);
        let q = [
            _mm256_castps256_ps128(lo),
            _mm256_castps256_ps128(hi),
            _mm256_extractf128_ps(lo, 1),
            _mm256_extractf128_ps(hi, 1),
        ];
        for (k, v) in q.iter().enumerate() {
            let r0 = bitrev[i + 2 * k] as usize;
            let r1 = bitrev[i + 2 * k + 1] as usize;
            _mm_storel_pd(y.add(2 * r0) as *mut f64, _mm_castps_pd(*v));
            _mm_storeh_pd(y.add(2 * r1) as *mut f64, _mm_castps_pd(*v));
        }
        i += 8;
    }
    i
}

/// MDCT post-rotation from both ends; returns iterations done.
#[target_feature(enable = "avx2")]
pub unsafe fn mdct_post_rotate(yp: &mut [f32], trig: &[f32], n2: usize, n4: usize) -> usize {
    let y = yp.as_mut_ptr();
    let t = trig.as_ptr();
    let iters = (n4 + 1) >> 1;
    let mut i = 0;
    // Front and back blocks stay disjoint while i + 8 <= n4 / 2.
    let _ = iters;
    while i + 8 <= n4 / 2 {
        let f = y.add(2 * i);
        let b = y.add(n2 - 16 - 2 * i);
        let (im0, re0) = deint(f);
        let (t0, t1) = deint(t.add(2 * i));
        let (im1, re1) = deint(b);
        let (u0, u1) = deint(t.add(n2 - 16 - 2 * i));
        let yr0 = _mm256_add_ps(_mm256_mul_ps(re0, t1), _mm256_mul_ps(im0, t0));
        let yi0 = _mm256_sub_ps(_mm256_mul_ps(re0, t0), _mm256_mul_ps(im0, t1));
        let yr1 = _mm256_add_ps(_mm256_mul_ps(re1, u1), _mm256_mul_ps(im1, u0));
        let yi1 = _mm256_sub_ps(_mm256_mul_ps(re1, u0), _mm256_mul_ps(im1, u1));
        interleave_store(f, yr0, reverse8(yi1));
        interleave_store(b, yr1, reverse8(yi0));
        i += 8;
    }
    i
}

/// Forward-MDCT pre-rotation (`yr = re*t0 - im*t1`, `yi = im*t0 + re*t1`, then
/// `* scale`) with bit-reversed stores into `f2` (interleaved re/im). Returns
/// the number of complex values done (multiple of 8).
#[target_feature(enable = "avx2")]
pub unsafe fn mdct_fwd_pre_rotate(f: &[f32], trig: &[f32], bitrev: &[i16], f2: *mut f32, n4: usize, scale: f32) -> usize {
    assert!(f.len() >= 2 * n4 && trig.len() >= 2 * n4 && bitrev.len() >= n4);
    let sc = _mm256_set1_ps(scale);
    let mut i = 0;
    while i + 8 <= n4 {
        let (re, im) = deint(f.as_ptr().add(2 * i));
        let (t1, t0) = deint(trig.as_ptr().add(2 * i));
        let yr = _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(re, t0), _mm256_mul_ps(im, t1)), sc);
        let yi = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(im, t0), _mm256_mul_ps(re, t1)), sc);
        let lo = _mm256_unpacklo_ps(yr, yi);
        let hi = _mm256_unpackhi_ps(yr, yi);
        let q = [
            _mm256_castps256_ps128(lo),
            _mm256_castps256_ps128(hi),
            _mm256_extractf128_ps(lo, 1),
            _mm256_extractf128_ps(hi, 1),
        ];
        for (k, v) in q.iter().enumerate() {
            let r0 = *bitrev.get_unchecked(i + 2 * k) as usize;
            let r1 = *bitrev.get_unchecked(i + 2 * k + 1) as usize;
            debug_assert!(r0 < n4 && r1 < n4);
            _mm_storel_pd(f2.add(2 * r0) as *mut f64, _mm_castps_pd(*v));
            _mm_storeh_pd(f2.add(2 * r1) as *mut f64, _mm_castps_pd(*v));
        }
        i += 8;
    }
    i
}

/// Forward-MDCT post-rotation for `stride == 1`: `out[2i] = im*t1 - re*t0`,
/// `out[n2-1-2i] = re*t1 + im*t0`. Works on front/back blocks of 8 complex
/// values; returns `start`, the number of complex values done at each end
/// (the caller finishes `start..n4-start` in scalar code).
#[target_feature(enable = "avx2")]
pub unsafe fn mdct_fwd_post_rotate(f2: &[f32], trig: &[f32], out: &mut [f32], n2: usize, n4: usize) -> usize {
    assert!(f2.len() >= n2 && trig.len() >= n2 && out.len() >= n2 && n2 == 2 * n4);
    let o = out.as_mut_ptr();
    let rot = |i: usize| {
        let (re, im) = deint(f2.as_ptr().add(2 * i));
        let (t1, t0) = deint(trig.as_ptr().add(2 * i));
        (
            _mm256_sub_ps(_mm256_mul_ps(im, t1), _mm256_mul_ps(re, t0)),
            _mm256_add_ps(_mm256_mul_ps(re, t1), _mm256_mul_ps(im, t0)),
        )
    };
    let mut i = 0;
    while i + 8 <= n4 {
        let j = n4 - 8 - i;
        if i > j || (j != i && j - i < 8) {
            break;
        }
        let (a1, a2) = rot(i);
        let (b1, b2) = rot(j);
        interleave_store(o.add(2 * i), a1, reverse8(b2));
        interleave_store(o.add(2 * j), b1, reverse8(a2));
        i += 8;
    }
    i
}

/// TDAC mirror over the first `overlap` samples; returns iterations done.
#[target_feature(enable = "avx2")]
pub unsafe fn mdct_mirror(out: &mut [f32], window: &[f32], overlap: usize) -> usize {
    let o = out.as_mut_ptr();
    let w = window.as_ptr();
    let mut i = 0;
    while i + 8 <= overlap / 2 {
        let x2 = _mm256_loadu_ps(o.add(i));
        let x1 = reverse8(_mm256_loadu_ps(o.add(overlap - 8 - i)));
        let wp1 = _mm256_loadu_ps(w.add(i));
        let wp2 = reverse8(_mm256_loadu_ps(w.add(overlap - 8 - i)));
        let a = _mm256_sub_ps(_mm256_mul_ps(x2, wp2), _mm256_mul_ps(x1, wp1));
        let b = _mm256_add_ps(_mm256_mul_ps(x2, wp1), _mm256_mul_ps(x1, wp2));
        _mm256_storeu_ps(o.add(i), a);
        _mm256_storeu_ps(o.add(overlap - 8 - i), reverse8(b));
        i += 8;
    }
    i
}

/// One pass of `exp_rotation1` with `stride >= 8`, 8 independent lanes at a
/// time (lanes within one stride never depend on each other). Same float ops
/// per element as the scalar loop. Returns the number of forward steps done.
#[target_feature(enable = "avx2")]
pub unsafe fn rot_forward(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) -> usize {
    let p = x.as_mut_ptr();
    let (vc, vs, vms) = (_mm256_set1_ps(c), _mm256_set1_ps(s), _mm256_set1_ps(-s));
    let mut i = 0;
    while i + 8 <= len - stride {
        let a = _mm256_loadu_ps(p.add(i));
        let b = _mm256_loadu_ps(p.add(i + stride));
        _mm256_storeu_ps(
            p.add(i + stride),
            _mm256_add_ps(_mm256_mul_ps(vc, b), _mm256_mul_ps(vs, a)),
        );
        _mm256_storeu_ps(
            p.add(i),
            _mm256_add_ps(_mm256_mul_ps(vc, a), _mm256_mul_ps(vms, b)),
        );
        i += 8;
    }
    i
}

/// Backward pass counterpart: processes steps from `top` downwards in blocks
/// of 8; returns the index below which the scalar loop must continue.
#[target_feature(enable = "avx2")]
pub unsafe fn rot_backward(x: &mut [f32], top: usize, stride: usize, c: f32, s: f32) -> isize {
    let p = x.as_mut_ptr();
    let (vc, vs, vms) = (_mm256_set1_ps(c), _mm256_set1_ps(s), _mm256_set1_ps(-s));
    let mut hi = top as isize; // next step index to process (inclusive)
    while hi - 7 >= 0 {
        let lo = (hi - 7) as usize;
        let a = _mm256_loadu_ps(p.add(lo));
        let b = _mm256_loadu_ps(p.add(lo + stride));
        _mm256_storeu_ps(
            p.add(lo + stride),
            _mm256_add_ps(_mm256_mul_ps(vc, b), _mm256_mul_ps(vs, a)),
        );
        _mm256_storeu_ps(
            p.add(lo),
            _mm256_add_ps(_mm256_mul_ps(vc, a), _mm256_mul_ps(vms, b)),
        );
        hi -= 8;
    }
    hi
}

/// `comb_filter_const` over `buf[o..o + n]` in place (period t >= 15, so the
/// 8 outputs of a block only read samples that are already final).
#[target_feature(enable = "avx2")]
pub unsafe fn comb_const(
    buf: &mut [f32],
    o: usize,
    n: usize,
    t: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) -> usize {
    let p = buf.as_mut_ptr();
    let (a0, a1, a2) = (
        _mm256_set1_ps(g10),
        _mm256_set1_ps(g11),
        _mm256_set1_ps(g12),
    );
    let mut k = 0;
    while k + 8 <= n {
        let q = p.add(o + k - t);
        let x0 = _mm256_loadu_ps(q.add(2));
        let x1 = _mm256_loadu_ps(q.add(1));
        let x2 = _mm256_loadu_ps(q);
        let x3 = _mm256_loadu_ps(q.sub(1));
        let x4 = _mm256_loadu_ps(q.sub(2));
        let mut y = _mm256_add_ps(_mm256_loadu_ps(p.add(o + k)), _mm256_mul_ps(a0, x2));
        y = _mm256_add_ps(y, _mm256_mul_ps(a1, _mm256_add_ps(x1, x3)));
        y = _mm256_add_ps(y, _mm256_mul_ps(a2, _mm256_add_ps(x0, x4)));
        _mm256_storeu_ps(p.add(o + k), y);
        k += 8;
    }
    k
}

/// Cross-faded part of `comb_filter` (first `overlap` samples).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn comb_overlap(
    buf: &mut [f32],
    off: usize,
    overlap: usize,
    t0: usize,
    t1: usize,
    g: [f32; 6],
    window: &[f32],
) -> usize {
    let p = buf.as_mut_ptr();
    let one = _mm256_set1_ps(1.0);
    let [g00, g01, g02, g10, g11, g12] = g.map(|v| _mm256_set1_ps(v));
    let mut i = 0;
    while i + 8 <= overlap {
        let w = _mm256_loadu_ps(window.as_ptr().add(i));
        let f = _mm256_mul_ps(w, w);
        let nf = _mm256_sub_ps(one, f);
        let b = p.add(off + i);
        let q0 = b.sub(t0);
        let q1 = b.sub(t1);
        let mut y = _mm256_loadu_ps(b);
        y = _mm256_add_ps(
            y,
            _mm256_mul_ps(_mm256_mul_ps(nf, g00), _mm256_loadu_ps(q0)),
        );
        y = _mm256_add_ps(
            y,
            _mm256_mul_ps(
                _mm256_mul_ps(nf, g01),
                _mm256_add_ps(_mm256_loadu_ps(q0.add(1)), _mm256_loadu_ps(q0.sub(1))),
            ),
        );
        y = _mm256_add_ps(
            y,
            _mm256_mul_ps(
                _mm256_mul_ps(nf, g02),
                _mm256_add_ps(_mm256_loadu_ps(q0.add(2)), _mm256_loadu_ps(q0.sub(2))),
            ),
        );
        y = _mm256_add_ps(y, _mm256_mul_ps(_mm256_mul_ps(f, g10), _mm256_loadu_ps(q1)));
        y = _mm256_add_ps(
            y,
            _mm256_mul_ps(
                _mm256_mul_ps(f, g11),
                _mm256_add_ps(_mm256_loadu_ps(q1.add(1)), _mm256_loadu_ps(q1.sub(1))),
            ),
        );
        y = _mm256_add_ps(
            y,
            _mm256_mul_ps(
                _mm256_mul_ps(f, g12),
                _mm256_add_ps(_mm256_loadu_ps(q1.add(2)), _mm256_loadu_ps(q1.sub(2))),
            ),
        );
        _mm256_storeu_ps(b, y);
        i += 8;
    }
    i
}

/// 4-lane variants of the rotation passes for 4 <= stride < 8.
#[target_feature(enable = "avx2")]
pub unsafe fn rot_forward4(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) -> usize {
    let p = x.as_mut_ptr();
    let (vc, vs, vms) = (_mm_set1_ps(c), _mm_set1_ps(s), _mm_set1_ps(-s));
    let mut i = 0;
    while i + 4 <= len - stride {
        let a = _mm_loadu_ps(p.add(i));
        let b = _mm_loadu_ps(p.add(i + stride));
        _mm_storeu_ps(
            p.add(i + stride),
            _mm_add_ps(_mm_mul_ps(vc, b), _mm_mul_ps(vs, a)),
        );
        _mm_storeu_ps(p.add(i), _mm_add_ps(_mm_mul_ps(vc, a), _mm_mul_ps(vms, b)));
        i += 4;
    }
    i
}

#[target_feature(enable = "avx2")]
pub unsafe fn rot_backward4(x: &mut [f32], top: usize, stride: usize, c: f32, s: f32) -> isize {
    let p = x.as_mut_ptr();
    let (vc, vs, vms) = (_mm_set1_ps(c), _mm_set1_ps(s), _mm_set1_ps(-s));
    let mut hi = top as isize;
    while hi - 3 >= 0 {
        let lo = (hi - 3) as usize;
        let a = _mm_loadu_ps(p.add(lo));
        let b = _mm_loadu_ps(p.add(lo + stride));
        _mm_storeu_ps(
            p.add(lo + stride),
            _mm_add_ps(_mm_mul_ps(vc, b), _mm_mul_ps(vs, a)),
        );
        _mm_storeu_ps(p.add(lo), _mm_add_ps(_mm_mul_ps(vc, a), _mm_mul_ps(vms, b)));
        hi -= 4;
    }
    hi
}

// ---------------------------------------------------------------------------
// Fast mode (not bit-exact): FMA on the two serial recurrences, which halves
// their per-step latency (one fused multiply-add instead of mul + add).

pub fn fma_available() -> bool {
    static A: OnceLock<bool> = OnceLock::new();
    *A.get_or_init(|| available() && std::arch::is_x86_feature_detected!("fma"))
}

/// Stride-1 `exp_rotation1` with the recurrence variable fused.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn rot1_fma(x: &mut [f32], len: usize, c: f32, s: f32) {
    let ms = -s;
    let p = x.as_mut_ptr();
    // Forward: chain through x[i+1] = c*x[i+1] + s*x[i].
    let mut x1 = *p;
    for i in 0..len - 1 {
        let x2 = *p.add(i + 1);
        let y = s.mul_add(x1, c * x2);
        *p.add(i) = c.mul_add(x1, ms * x2);
        x1 = y;
    }
    *p.add(len - 1) = x1;
    if len < 3 {
        return;
    }
    // Backward: chain through x[i] = c*x[i] - s*x[i+1].
    let mut x2 = *p.add(len - 2);
    for i in (0..=len - 3).rev() {
        let x1 = *p.add(i);
        *p.add(i + 1) = c.mul_add(x2, s * x1);
        x2 = ms.mul_add(x2, c * x1);
    }
    *p = x2;
}

/// Stereo de-emphasis with t_j = fma(coef, t_{j-1}, x_j + tiny).
#[target_feature(enable = "avx2,fma")]
pub unsafe fn deemph_fma(
    x0: &[f32],
    x1: &[f32],
    pcm: &mut [f32],
    coef: f32,
    mem: [f32; 2],
) -> [f32; 2] {
    let n = x0.len();
    // mem holds coef * t_prev; recover t_prev for the fused form.
    let (mut t0, mut t1) = (mem[0] / coef, mem[1] / coef);
    let scale = 1.0f32 / 32768.0;
    for j in 0..n {
        t0 = coef.mul_add(t0, *x0.get_unchecked(j) + 1e-30f32);
        t1 = coef.mul_add(t1, *x1.get_unchecked(j) + 1e-30f32);
        *pcm.get_unchecked_mut(2 * j) = scale * t0;
        *pcm.get_unchecked_mut(2 * j + 1) = scale * t1;
    }
    [coef * t0, coef * t1]
}

/// `r[ix] = s[ix] - sum_j s[ix-1-j] * a[j]` (taps added left to right, product rounded before
/// the add: no FMA) for eight consecutive `ix` at a time, starting at `order`. Every lane
/// performs the scalar operations in the scalar order. Returns the first `ix` not done
/// (the caller finishes `ix..length` in scalar code).
#[target_feature(enable = "avx2")]
pub unsafe fn lpc_analysis_filter(r: &mut [f32], a: &[f32], s: &[f32], length: usize, order: usize) -> usize {
    assert!(order >= 1 && a.len() >= order && s.len() >= length && r.len() >= length);
    let mut ix = order;
    while ix + 8 <= length {
        let p = s.as_ptr().add(ix - 1);
        let mut pred = _mm256_mul_ps(_mm256_loadu_ps(p), _mm256_set1_ps(a[0]));
        for j in 1..order {
            let v = _mm256_loadu_ps(p.sub(j));
            pred = _mm256_add_ps(pred, _mm256_mul_ps(v, _mm256_set1_ps(a[j])));
        }
        let cur = _mm256_loadu_ps(s.as_ptr().add(ix));
        _mm256_storeu_ps(r.as_mut_ptr().add(ix), _mm256_sub_ps(cur, pred));
        ix += 8;
    }
    ix
}

/// Fast mode (encoder, not bit-exact): `s[n] = a1 * s[n-1] + a2 * s[n-2] + u[n]` for
/// `n in 0..u.len()`, with `carry = (s[-1], s[-2])`; returns `(s[last], s[last-1])`.
/// Eight outputs per block: the input part is a lower-triangular 8x8 product with the
/// impulse response (independent of earlier blocks, so it pipelines), and only the two
/// carried states chain from block to block (permute + two FMAs per 8 samples instead
/// of a multiply-add per sample). Coefficients from f64; |roots| < 1 assumed.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn lin_rec2(a1: f32, a2: f32, u: &[f32], s: &mut [f32], carry: (f32, f32)) -> (f32, f32) {
    let n = u.len();
    assert!(s.len() >= n);
    let (a1d, a2d) = (a1 as f64, a2 as f64);
    // h: impulse response; g1/g2: response to s[-1] = 1 / s[-2] = 1.
    let mut hpad = [0.0f32; 16];
    let (mut h, mut g1, mut g2) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
    for k in 0..8 {
        let p = |v: &[f64; 8], i: isize, m1: f64, m2: f64| -> f64 {
            if i >= 0 { v[i as usize] } else if i == -1 { m1 } else { m2 }
        };
        let ki = k as isize;
        h[k] = if k == 0 { 1.0 } else { a1d * p(&h, ki - 1, 0.0, 0.0) + a2d * p(&h, ki - 2, 0.0, 0.0) };
        g1[k] = a1d * p(&g1, ki - 1, 1.0, 0.0) + a2d * p(&g1, ki - 2, 1.0, 0.0);
        g2[k] = a1d * p(&g2, ki - 1, 0.0, 1.0) + a2d * p(&g2, ki - 2, 0.0, 1.0);
        hpad[7 + k] = h[k] as f32;
    }
    let g1v = _mm256_setr_ps(g1[0] as f32, g1[1] as f32, g1[2] as f32, g1[3] as f32, g1[4] as f32, g1[5] as f32, g1[6] as f32, g1[7] as f32);
    let g2v = _mm256_setr_ps(g2[0] as f32, g2[1] as f32, g2[2] as f32, g2[3] as f32, g2[4] as f32, g2[5] as f32, g2[6] as f32, g2[7] as f32);
    let cols: [__m256; 8] = std::array::from_fn(|j| _mm256_loadu_ps(hpad.as_ptr().add(7 - j)));
    let (mut c1, mut c2) = (_mm256_set1_ps(carry.0), _mm256_set1_ps(carry.1));
    let (i7, i6) = (_mm256_set1_epi32(7), _mm256_set1_epi32(6));
    let up = u.as_ptr();
    let sp = s.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= n {
        let b = up.add(i);
        let mut p0 = _mm256_mul_ps(_mm256_set1_ps(*b), cols[0]);
        let mut p1 = _mm256_mul_ps(_mm256_set1_ps(*b.add(1)), cols[1]);
        p0 = _mm256_fmadd_ps(_mm256_set1_ps(*b.add(2)), cols[2], p0);
        p1 = _mm256_fmadd_ps(_mm256_set1_ps(*b.add(3)), cols[3], p1);
        p0 = _mm256_fmadd_ps(_mm256_set1_ps(*b.add(4)), cols[4], p0);
        p1 = _mm256_fmadd_ps(_mm256_set1_ps(*b.add(5)), cols[5], p1);
        p0 = _mm256_fmadd_ps(_mm256_set1_ps(*b.add(6)), cols[6], p0);
        p1 = _mm256_fmadd_ps(_mm256_set1_ps(*b.add(7)), cols[7], p1);
        let part = _mm256_add_ps(p0, p1);
        let v = _mm256_fmadd_ps(g1v, c1, _mm256_fmadd_ps(g2v, c2, part));
        _mm256_storeu_ps(sp.add(i), v);
        c1 = _mm256_permutevar8x32_ps(v, i7);
        c2 = _mm256_permutevar8x32_ps(v, i6);
        i += 8;
    }
    let (mut s1, mut s2) = (_mm256_cvtss_f32(c1), _mm256_cvtss_f32(c2));
    if i == 0 {
        (s1, s2) = carry;
    }
    while i < n {
        let v = a1.mul_add(s1, a2.mul_add(s2, *up.add(i)));
        *sp.add(i) = v;
        s2 = s1;
        s1 = v;
        i += 1;
    }
    (s1, s2)
}

#[cfg(test)]
mod lin_rec_tests {
    #[test]
    fn lin_rec2_matches_f64() {
        if !super::fma_available() {
            return;
        }
        let mut seed = 3u32;
        let mut r = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for &(a1, a2) in &[(0.999f32, 0.0f32), (1.0, -0.5), (-0.6074371, 0.0), (0.875, 0.0), (0.3, 0.2)] {
            for n in [0usize, 1, 7, 8, 9, 31, 540, 1080] {
                let u: Vec<f32> = (0..n).map(|_| r() * 1000.0).collect();
                let mut s = vec![0.0f32; n];
                let c = (r() * 50.0, r() * 50.0);
                let last = unsafe { super::lin_rec2(a1, a2, &u, &mut s, c) };
                let (mut p1, mut p2) = (c.0 as f64, c.1 as f64);
                let mut maxerr = 0.0f64;
                for i in 0..n {
                    let v = a1 as f64 * p1 + a2 as f64 * p2 + u[i] as f64;
                    maxerr = maxerr.max((v - s[i] as f64).abs());
                    p2 = p1;
                    p1 = v;
                }
                assert!(maxerr < 1e-2, "a1 {a1} a2 {a2} n {n} err {maxerr}");
                if n > 0 {
                    assert!((last.0 as f64 - p1).abs() < 1e-2);
                }
            }
        }
    }
}

/// Fast-mode scratch (reused per thread so the per-call buffers are not zeroed).
pub fn with_scratch<R>(f: impl FnOnce(&mut [f32]) -> R) -> R {
    use std::cell::RefCell;
    thread_local! {
        static S: RefCell<Vec<f32>> = RefCell::new(vec![0.0; 8192]);
    }
    S.with(|s| f(&mut s.borrow_mut()))
}

/// Fast mode, long bands: stride-1 `exp_rotation1` with both carried recurrences
/// (forward x1' = s x1 + c x[i+1], backward x2' = -s x2 + c x[i]) as blocked scans.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn rot1_scan(x: &mut [f32], c: f32, s: f32) {
    let len = x.len();
    debug_assert!((2..=1024).contains(&len));
    with_scratch(|sc| {
    let (u, t) = sc.split_at_mut(1024);
    // forward
    for j in 0..len - 1 {
        u[j] = c * x[j + 1];
    }
    unsafe { lin_rec2(s, 0.0, &u[..len - 1], &mut t[..len - 1], (x[0], 0.0)) };
    let mut prev = x[0];
    for i in 0..len - 1 {
        let nx = c * prev - s * x[i + 1];
        prev = t[i];
        x[i] = nx;
    }
    x[len - 1] = t[len - 2];
    if len < 3 {
        return;
    }
    // backward, j-th step handles i = len - 3 - j
    let m = len - 2;
    for j in 0..m {
        u[j] = c * x[len - 3 - j];
    }
    let x2_0 = x[len - 2];
    unsafe { lin_rec2(-s, 0.0, &u[..m], &mut t[..m], (x2_0, 0.0)) };
    for j in 0..m {
        let i = len - 3 - j;
        let before = if j == 0 { x2_0 } else { t[j - 1] };
        x[i + 1] = c * before + s * x[i];
    }
    x[0] = t[m - 1];
    })
}

#[cfg(test)]
mod rot_scan_tests {
    #[test]
    fn rot1_scan_close_to_exact() {
        if !super::fma_available() {
            return;
        }
        let mut seed = 5u32;
        let mut r = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for len in [2usize, 3, 4, 9, 16, 33, 64, 176] {
            for _ in 0..20 {
                let th = r() + 0.6;
                let (c, s) = (th.cos(), th.sin());
                let x0: Vec<f32> = (0..len).map(|_| r()).collect();
                let mut a = x0.clone();
                let mut b = x0.clone();
                unsafe { super::rot1_scan(&mut a, c, s) };
                unsafe { super::rot1_fma(&mut b, len, c, s) };
                for (p, q) in a.iter().zip(&b) {
                    assert!((p - q).abs() < 1e-4, "len {len}: {p} vs {q}");
                }
            }
        }
    }
}

/// Fast mode helpers (AVX2): `e[i] = y[2i]^2 + y[2i+1]^2`.
#[target_feature(enable = "avx2")]
pub unsafe fn pair_energy(y: &[f32], e: &mut [f32]) {
    let n = e.len().min(y.len() / 2);
    let (yp, ep) = (y.as_ptr(), e.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        let a = _mm256_loadu_ps(yp.add(2 * i));
        let b = _mm256_loadu_ps(yp.add(2 * i + 8));
        let h = _mm256_hadd_ps(_mm256_mul_ps(a, a), _mm256_mul_ps(b, b));
        _mm256_storeu_ps(ep.add(i), _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(h))));
        i += 8;
    }
    while i < n {
        *ep.add(i) = y[2 * i] * y[2 * i] + y[2 * i + 1] * y[2 * i + 1];
        i += 1;
    }
}

/// `dst[i] = k * src[n - 1 - i]`.
#[target_feature(enable = "avx2")]
pub unsafe fn rev_scale(src: &[f32], dst: &mut [f32], k: f32) {
    let n = src.len().min(dst.len());
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let kv = _mm256_set1_ps(k);
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(src.as_ptr().add(n - 8 - i));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(kv, _mm256_permutevar8x32_ps(v, rev)));
        i += 8;
    }
    while i < n {
        dst[i] = k * src[n - 1 - i];
        i += 1;
    }
}

/// max(0, max(v)) for finite inputs.
#[target_feature(enable = "avx2")]
pub unsafe fn max_pos(v: &[f32]) -> f32 {
    let mut m = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= v.len() {
        m = _mm256_max_ps(m, _mm256_loadu_ps(v.as_ptr().add(i)));
        i += 8;
    }
    let mut a = [0.0f32; 8];
    _mm256_storeu_ps(a.as_mut_ptr(), m);
    let mut r = a.iter().fold(0.0f32, |x, &y| x.max(y));
    for &x in &v[i..] {
        r = r.max(x);
    }
    r
}
