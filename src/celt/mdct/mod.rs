//! Inverse MDCT via the mixed-radix kiss FFT (`celt/mdct.c`, `celt/kiss_fft.c`),
//! float build, operation-for-operation.

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;
#[cfg(target_arch = "aarch64")]
pub(crate) mod imdct_neon;
#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;


use crate::celt::modes::*;

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Cpx {
    pub r: f32,
    pub i: f32,
}

struct FftState {
    nfft: usize,
    shift: i32,
    factors: &'static [i16; 16],
    bitrev: &'static [i16],
}

fn fft_state(k: usize) -> FftState {
    match k {
        0 => FftState { nfft: FFT0_NFFT, shift: FFT0_SHIFT, factors: &FFT0_FACTORS, bitrev: &FFT0_BITREV },
        1 => FftState { nfft: FFT1_NFFT, shift: FFT1_SHIFT, factors: &FFT1_FACTORS, bitrev: &FFT1_BITREV },
        2 => FftState { nfft: FFT2_NFFT, shift: FFT2_SHIFT, factors: &FFT2_FACTORS, bitrev: &FFT2_BITREV },
        _ => FftState { nfft: FFT3_NFFT, shift: FFT3_SHIFT, factors: &FFT3_FACTORS, bitrev: &FFT3_BITREV },
    }
}

/// `(radix, fstride already shifted, m)` of every radix-3/4/5 stage with `m > 1` of the four CELT
/// FFT sizes (480, 240, 120, 60): the keys of the SIMD butterflies' per-stage twiddle tables.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) const FFT_STAGES: [(usize, usize, usize); 10] = [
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

fn tw(i: usize) -> Cpx {
    Cpx { r: TWIDDLE_RE[i], i: TWIDDLE_IM[i] }
}

/// `a * b + c`, fused when `F` (stock arm64 mode: clang contracts these C expressions).
#[inline(always)]
fn mad<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    crate::arch::mathops::madd(a, b, c, F)
}
/// `C_MUL`; with `F` as clang builds it for arm64: `fma(a.r, b.r, -(a.i*b.i))`, `fma(a.r, b.i, a.i*b.r)`.
#[inline(always)]
fn cmul_f<const F: bool>(a: Cpx, b: Cpx) -> Cpx {
    Cpx { r: mad::<F>(a.r, b.r, -(a.i * b.i)), i: mad::<F>(a.r, b.i, a.i * b.r) }
}
#[inline(always)]
fn cadd(a: Cpx, b: Cpx) -> Cpx {
    Cpx { r: a.r + b.r, i: a.i + b.i }
}
#[inline(always)]
fn csub(a: Cpx, b: Cpx) -> Cpx {
    Cpx { r: a.r - b.r, i: a.i - b.i }
}

fn bfly2(f: &mut [Cpx], n: usize) {
    let tw = 0.7071067812f32;
    let mut o = 0;
    for _ in 0..n {
        let (a, b) = f[o..o + 8].split_at_mut(4);
        let t = b[0];
        b[0] = csub(a[0], t);
        a[0] = cadd(a[0], t);
        let t = Cpx { r: (b[1].r + b[1].i) * tw, i: (b[1].i - b[1].r) * tw };
        b[1] = csub(a[1], t);
        a[1] = cadd(a[1], t);
        let t = Cpx { r: b[2].i, i: -b[2].r };
        b[2] = csub(a[2], t);
        a[2] = cadd(a[2], t);
        let t = Cpx { r: (b[3].i - b[3].r) * tw, i: -(b[3].i + b[3].r) * tw };
        b[3] = csub(a[3], t);
        a[3] = cadd(a[3], t);
        o += 8;
    }
}

fn bfly4<const F: bool>(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    if m == 1 {
        let mut o = 0;
        for _ in 0..n {
            let s0 = csub(f[o], f[o + 2]);
            f[o] = cadd(f[o], f[o + 2]);
            let mut s1 = cadd(f[o + 1], f[o + 3]);
            f[o + 2] = csub(f[o], s1);
            f[o] = cadd(f[o], s1);
            s1 = csub(f[o + 1], f[o + 3]);
            f[o + 1] = Cpx { r: s0.r + s1.i, i: s0.i - s1.r };
            f[o + 3] = Cpx { r: s0.r - s1.i, i: s0.i + s1.r };
            o += 4;
        }
    } else {
        let (m2, m3) = (2 * m, 3 * m);
        for i in 0..n {
            let base = i * mm;
            for j in 0..m {
                let o = base + j;
                let s0 = cmul_f::<F>(f[o + m], tw(j * fstride));
                let s1 = cmul_f::<F>(f[o + m2], tw(j * fstride * 2));
                let s2 = cmul_f::<F>(f[o + m3], tw(j * fstride * 3));
                let s5 = csub(f[o], s1);
                f[o] = cadd(f[o], s1);
                let s3 = cadd(s0, s2);
                let s4 = csub(s0, s2);
                f[o + m2] = csub(f[o], s3);
                f[o] = cadd(f[o], s3);
                f[o + m] = Cpx { r: s5.r + s4.i, i: s5.i - s4.r };
                f[o + m3] = Cpx { r: s5.r - s4.i, i: s5.i + s4.r };
            }
        }
    }
}

fn bfly3<const F: bool>(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    let m2 = 2 * m;
    let epi3 = tw(fstride * m);
    for i in 0..n {
        let base = i * mm;
        for j in 0..m {
            let o = base + j;
            let s1 = cmul_f::<F>(f[o + m], tw(j * fstride));
            let s2 = cmul_f::<F>(f[o + m2], tw(j * fstride * 2));
            let s3 = cadd(s1, s2);
            let mut s0 = csub(s1, s2);
            // Fout->r - HALF_OF(s3.r): fused with F
            f[o + m] = Cpx { r: mad::<F>(-s3.r, 0.5f32, f[o].r), i: mad::<F>(-s3.i, 0.5f32, f[o].i) };
            s0.r *= epi3.i;
            s0.i *= epi3.i;
            f[o] = cadd(f[o], s3);
            f[o + m2] = Cpx { r: f[o + m].r + s0.i, i: f[o + m].i - s0.r };
            f[o + m] = Cpx { r: f[o + m].r - s0.i, i: f[o + m].i + s0.r };
        }
    }
}

fn bfly5<const F: bool>(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    let ya = tw(fstride * m);
    let yb = tw(fstride * 2 * m);
    for i in 0..n {
        let base = i * mm;
        for u in 0..m {
            let (o0, o1, o2, o3, o4) = (base + u, base + u + m, base + u + 2 * m, base + u + 3 * m, base + u + 4 * m);
            let s0 = f[o0];
            let s1 = cmul_f::<F>(f[o1], tw(u * fstride));
            let s2 = cmul_f::<F>(f[o2], tw(2 * u * fstride));
            let s3 = cmul_f::<F>(f[o3], tw(3 * u * fstride));
            let s4 = cmul_f::<F>(f[o4], tw(4 * u * fstride));
            let s7 = cadd(s1, s4);
            let s10 = csub(s1, s4);
            let s8 = cadd(s2, s3);
            let s9 = csub(s2, s3);
            f[o0].r += s7.r + s8.r;
            f[o0].i += s7.i + s8.i;
            // `s0 + (p*q + r*t)`: only the inner sum is fused (its left product) with F
            let s5 = Cpx { r: s0.r + mad::<F>(s7.r, ya.r, s8.r * yb.r), i: s0.i + mad::<F>(s7.i, ya.r, s8.i * yb.r) };
            let s6 = Cpx { r: mad::<F>(s10.i, ya.i, s9.i * yb.i), i: -mad::<F>(s10.r, ya.i, s9.r * yb.i) };
            f[o1] = csub(s5, s6);
            f[o4] = cadd(s5, s6);
            let s11 = Cpx { r: s0.r + mad::<F>(s7.r, yb.r, s8.r * ya.r), i: s0.i + mad::<F>(s7.i, yb.r, s8.i * ya.r) };
            let s12 = Cpx { r: mad::<F>(s9.i, ya.i, -(s10.i * yb.i)), i: mad::<F>(s10.r, yb.i, -(s9.r * ya.i)) };
            f[o2] = cadd(s11, s12);
            f[o3] = csub(s11, s12);
        }
    }
}

fn fft_impl(st: &FftState, fout: &mut [Cpx]) {
    let shift = if st.shift > 0 { st.shift as usize } else { 0 };
    let mut fstride = [0usize; 9];
    fstride[0] = 1;
    let mut l = 0;
    let mut m;
    loop {
        let p = st.factors[2 * l] as usize;
        m = st.factors[2 * l + 1] as usize;
        fstride[l + 1] = fstride[l] * p;
        l += 1;
        if m == 1 {
            break;
        }
    }
    m = st.factors[2 * l - 1] as usize;
    #[cfg(target_arch = "x86_64")]
    let simd = crate::arch::cpu::avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    #[cfg(target_arch = "aarch64")]
    let neon = crate::arch::cpu::neon();
    if crate::arch::stock_x86::arm_fma() {
        // stock arm64: libopus's C butterflies as clang contracts them (no NEON FFT in that build)
        for i in (0..l).rev() {
            let m2 = if i != 0 { st.factors[2 * i - 1] as usize } else { 1 };
            let fs = fstride[i] << shift;
            #[cfg(target_arch = "aarch64")]
            if neon {
                use crate::celt::mdct::neon as v;
                match st.factors[2 * i] {
                    2 => v::bfly2(fout, fstride[i]),
                    4 if m == 1 => {
                        let done = v::bfly4_m1(fout, fstride[i]);
                        if done < fstride[i] {
                            bfly4::<true>(&mut fout[4 * done..], fs, 1, fstride[i] - done, m2);
                        }
                    }
                    4 => v::bfly4::<true>(fout, fs, m, fstride[i], m2),
                    3 => v::bfly3::<true>(fout, fs, m, fstride[i], m2),
                    5 => v::bfly5::<true>(fout, fs, m, fstride[i], m2),
                    _ => unreachable!(),
                }
                m = m2;
                continue;
            }
            match st.factors[2 * i] {
                2 => bfly2(fout, fstride[i]),
                4 => bfly4::<true>(fout, fs, m, fstride[i], m2),
                3 => bfly3::<true>(fout, fs, m, fstride[i], m2),
                5 => bfly5::<true>(fout, fs, m, fstride[i], m2),
                _ => unreachable!(),
            }
            m = m2;
        }
        return;
    }
    for i in (0..l).rev() {
        let m2 = if i != 0 { st.factors[2 * i - 1] as usize } else { 1 };
        let fs = fstride[i] << shift;
        if simd {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use crate::celt::mdct::avx2 as v;
                match st.factors[2 * i] {
                    2 => v::bfly2(fout, fstride[i]),
                    4 if m == 1 => {
                        let done = v::bfly4_m1(fout, fstride[i]);
                        if done < fstride[i] {
                            bfly4::<false>(&mut fout[4 * done..], fs, 1, fstride[i] - done, m2);
                        }
                    }
                    4 => v::bfly4(fout, fs, m, fstride[i], m2),
                    3 => v::bfly3(fout, fs, m, fstride[i], m2),
                    5 => v::bfly5(fout, fs, m, fstride[i], m2),
                    _ => unreachable!(),
                }
            }
        } else {
            #[cfg(target_arch = "aarch64")]
            if neon {
                use crate::celt::mdct::neon as v;
                match st.factors[2 * i] {
                    2 => v::bfly2(fout, fstride[i]),
                    4 if m == 1 => {
                        let done = v::bfly4_m1(fout, fstride[i]);
                        if done < fstride[i] {
                            bfly4::<false>(&mut fout[4 * done..], fs, 1, fstride[i] - done, m2);
                        }
                    }
                    4 => v::bfly4::<false>(fout, fs, m, fstride[i], m2),
                    3 => v::bfly3::<false>(fout, fs, m, fstride[i], m2),
                    5 => v::bfly5::<false>(fout, fs, m, fstride[i], m2),
                    _ => unreachable!(),
                }
                m = m2;
                continue;
            }
            match st.factors[2 * i] {
                2 => bfly2(fout, fstride[i]),
                4 => bfly4::<false>(fout, fs, m, fstride[i], m2),
                3 => bfly3::<false>(fout, fs, m, fstride[i], m2),
                5 => bfly5::<false>(fout, fs, m, fstride[i], m2),
                _ => unreachable!(),
            }
        }
        m = m2;
    }
}

/// `clt_mdct_backward_c`: `input` is read with `stride` starting at `in_off`;
/// `out` is the output region (at least N2 + overlap long).
pub fn mdct_backward(input: &[f32], in_off: usize, out: &mut [f32], shift: usize, stride: usize) {
    let overlap = WINDOW.len();
    let mut n = 1920usize;
    let mut trig_off = 0usize;
    for _ in 0..shift {
        n >>= 1;
        trig_off += n;
    }
    let trig = &MDCT_TRIG[trig_off..];
    let n2 = n >> 1;
    let n4 = n >> 2;
    let st = fft_state(shift);
    debug_assert_eq!(st.nfft, n4);
    let half = overlap >> 1;
    {
        let yp = &mut out[half..half + n2];
        #[allow(unused_mut)]
        let mut start = 0usize;
        #[cfg(target_arch = "x86_64")]
        if crate::arch::cpu::avx2() {
            start = unsafe { crate::celt::mdct::avx2::mdct_pre_rotate(input, in_off, stride, trig, st.bitrev, yp, n2, n4) };
        }
        #[cfg(target_arch = "aarch64")]
        if crate::arch::cpu::neon() {
            start = if crate::arch::stock_x86::dec_fast() {
                crate::celt::mdct::imdct_neon::mdct_pre_rotate::<true>(input, in_off, stride, trig, st.bitrev, yp, n2, n4)
            } else {
                crate::celt::mdct::imdct_neon::mdct_pre_rotate::<false>(input, in_off, stride, trig, st.bitrev, yp, n2, n4)
            };
        }
        let mut xp1 = in_off + 2 * stride * start;
        // Wraps (unused) when the SIMD path did every iteration.
        let mut xp2 = (in_off + stride * (n2 - 1)).wrapping_sub(2 * stride * start);
        for i in start..n4 {
            let rev = st.bitrev[i] as usize;
            let x1 = input[xp1];
            let x2 = input[xp2];
            let yr = x2 * trig[2 * i + 1] + x1 * trig[2 * i];
            let yi = x1 * trig[2 * i + 1] - x2 * trig[2 * i];
            yp[2 * rev + 1] = yr;
            yp[2 * rev] = yi;
            xp1 += 2 * stride;
            xp2 = xp2.wrapping_sub(2 * stride);
        }
    }
    {
        // SAFETY: Cpx is repr(C) of two f32, and the region has n2 = 2*n4 floats.
        let buf = &mut out[half..half + n2];
        let cpx = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut Cpx, n4) };
        fft_impl(&st, cpx);
    }
    {
        let yp = &mut out[half..half + n2];
        #[allow(unused_mut)]
        let mut start = 0usize;
        #[cfg(target_arch = "x86_64")]
        if crate::arch::cpu::avx2() {
            start = unsafe { crate::celt::mdct::avx2::mdct_post_rotate(yp, trig, n2, n4) };
        }
        #[cfg(target_arch = "aarch64")]
        if crate::arch::cpu::neon() {
            start = if crate::arch::stock_x86::dec_fast() {
                crate::celt::mdct::imdct_neon::mdct_post_rotate::<true>(yp, trig, n2, n4)
            } else {
                crate::celt::mdct::imdct_neon::mdct_post_rotate::<false>(yp, trig, n2, n4)
            };
        }
        let mut p0 = 2 * start;
        let mut p1 = n2 - 2 - 2 * start;
        for i in start..(n4 + 1) >> 1 {
            let re = yp[p0 + 1];
            let im = yp[p0];
            let t0 = trig[2 * i];
            let t1 = trig[2 * i + 1];
            let yr = re * t1 + im * t0;
            let yi = re * t0 - im * t1;
            let re = yp[p1 + 1];
            let im = yp[p1];
            yp[p0] = yr;
            yp[p1 + 1] = yi;
            let t0 = trig[2 * (n4 - i - 1)];
            let t1 = trig[2 * (n4 - i - 1) + 1];
            let yr = re * t1 + im * t0;
            let yi = re * t0 - im * t1;
            yp[p1] = yr;
            yp[p0 + 1] = yi;
            p0 += 2;
            p1 = p1.wrapping_sub(2);
        }
    }
    {
        #[allow(unused_mut)]
        let mut start = 0usize;
        #[cfg(target_arch = "x86_64")]
        if crate::arch::cpu::avx2() {
            start = unsafe { crate::celt::mdct::avx2::mdct_mirror(out, &WINDOW, overlap) };
        }
        #[cfg(target_arch = "aarch64")]
        if crate::arch::cpu::neon() {
            start = if crate::arch::stock_x86::dec_fast() {
                crate::celt::mdct::imdct_neon::mdct_mirror::<true>(out, &WINDOW, overlap)
            } else {
                crate::celt::mdct::imdct_neon::mdct_mirror::<false>(out, &WINDOW, overlap)
            };
        }
        let mut xp1 = overlap - 1 - start;
        let mut yp1 = start;
        for i in start..overlap / 2 {
            let wp1 = WINDOW[i];
            let wp2 = WINDOW[overlap - 1 - i];
            let x1 = out[xp1];
            let x2 = out[yp1];
            out[yp1] = x2 * wp2 - x1 * wp1;
            out[xp1] = x2 * wp1 + x1 * wp2;
            yp1 += 1;
            xp1 -= 1;
        }
    }
}

/// `clt_mdct_forward_c` (float build): `input` holds `n2 + overlap` samples of
/// one block; `out` receives `n2` coefficients interleaved with `stride`.
pub fn mdct_forward(input: &[f32], out: &mut [f32], shift: usize, stride: usize) {
    // Scratch is sized to the transform (n2 floats, n4 complex values): the
    // short-block transforms would otherwise zero 7.5 KB per call.
    if crate::arch::stock_x86::arm_fma() {
        return match shift {
            0 => mdct_forward_n::<960, 480, true>(input, out, shift, stride),
            1 => mdct_forward_n::<480, 240, true>(input, out, shift, stride),
            2 => mdct_forward_n::<240, 120, true>(input, out, shift, stride),
            _ => mdct_forward_n::<120, 60, true>(input, out, shift, stride),
        };
    }
    match shift {
        0 => mdct_forward_n::<960, 480, false>(input, out, shift, stride),
        1 => mdct_forward_n::<480, 240, false>(input, out, shift, stride),
        2 => mdct_forward_n::<240, 120, false>(input, out, shift, stride),
        _ => mdct_forward_n::<120, 60, false>(input, out, shift, stride),
    }
}

/// First loop of the forward MDCT's window/shuffle/fold, iterations `i0..i1` (the overlap at the
/// start: `x[xp1 + n2]`, `x[xp2]`, ... with `xp1 = half + 2i`, `xp2 = n2 - 1 + half - 2i`).
fn fold_head<const F: bool>(x: &[f32], f: &mut [f32], n2: usize, half: usize, i0: usize, i1: usize) {
    for i in i0..i1 {
        let (xp1, xp2) = (half + 2 * i, n2 - 1 + half - 2 * i);
        let (wp1, wp2) = (half + 2 * i, half - 1 - 2 * i);
        f[2 * i] = mad::<F>(x[xp1 + n2], WINDOW[wp2], x[xp2] * WINDOW[wp1]);
        f[2 * i + 1] = mad::<F>(x[xp1], WINDOW[wp1], -(x[xp2 - n2] * WINDOW[wp2]));
    }
}

/// Middle loop of the fold: no window, `f[2i] = x[xp2]`, `f[2i + 1] = x[xp1]`.
fn fold_mid(x: &[f32], f: &mut [f32], n2: usize, half: usize, i0: usize, i1: usize) {
    for i in i0..i1 {
        f[2 * i] = x[n2 - 1 + half - 2 * i];
        f[2 * i + 1] = x[half + 2 * i];
    }
}

/// Last loop of the fold (the overlap at the end), iterations `i0..i1` where `tail_start` is the
/// first one (`wp1 = 2 (i - tail_start)`).
fn fold_tail<const F: bool>(x: &[f32], f: &mut [f32], n2: usize, half: usize, tail_start: usize, i0: usize, i1: usize) {
    let overlap = WINDOW.len();
    for i in i0..i1 {
        let (xp1, xp2) = (half + 2 * i, n2 - 1 + half - 2 * i);
        let wp1 = 2 * (i - tail_start);
        let wp2 = overlap - 1 - wp1;
        f[2 * i] = mad::<F>(-x[xp1 - n2], WINDOW[wp1], x[xp2] * WINDOW[wp2]);
        f[2 * i + 1] = mad::<F>(x[xp1], WINDOW[wp2], x[xp2 + n2] * WINDOW[wp1]);
    }
}

/// `F`: stock arm64 mode, the `a*b +- c*d` of the C source fused as clang contracts them
/// (`fma(a, b, +-(c*d))`; line 187's `-a*b + c*d` as `fma(-a, b, c*d)`), scalar loops only.
fn mdct_forward_n<const N2: usize, const N4: usize, const F: bool>(
    input: &[f32],
    out: &mut [f32],
    shift: usize,
    stride: usize,
) {
    let overlap = WINDOW.len();
    let mut n = 1920usize;
    let mut trig_off = 0usize;
    for _ in 0..shift {
        n >>= 1;
        trig_off += n;
    }
    let trig = &MDCT_TRIG[trig_off..];
    let n2 = n >> 1;
    let n4 = n >> 2;
    let st = fft_state(shift);
    debug_assert_eq!(st.nfft, n4);
    let scale = [FFT0_SCALE, FFT1_SCALE, FFT2_SCALE, FFT3_SCALE][shift];
    debug_assert!(n2 == N2 && n4 == N4);
    let mut f = [0f32; N2];
    let mut f2 = [Cpx::default(); N4];
    let half = overlap >> 1;
    // Window, shuffle, fold. [a, b, c, d] -> (-d-cR, -b+aR) ...
    {
        let l1 = (overlap + 3) >> 2;
        let (mid_end, tail_start) = (n4 - l1, n4 - l1);
        #[allow(unused_mut)]
        let (mut i, mut j, mut k) = (0usize, l1, tail_start);
        #[cfg(target_arch = "aarch64")]
        if crate::arch::cpu::neon() {
            use crate::celt::mdct::imdct_neon as v;
            i = v::fold_head::<F>(input, &mut f, &WINDOW, n2, half, l1);
            j = v::fold_mid(input, &mut f, n2, half, l1, mid_end);
            k = v::fold_tail::<F>(input, &mut f, &WINDOW, n2, half, tail_start, n4);
        }
        fold_head::<F>(input, &mut f, n2, half, i, l1);
        fold_mid(input, &mut f, n2, half, j, mid_end);
        fold_tail::<F>(input, &mut f, n2, half, tail_start, k, n4);
    }
    // Pre-rotation
    #[allow(unused_mut)]
    let mut pre_start = 0usize;
    #[cfg(target_arch = "x86_64")]
    if !F && crate::arch::cpu::avx2() {
        // SAFETY: f2 is repr(C) Cpx (2 f32 each); bit-reversed indices are < n4.
        pre_start = unsafe {
            crate::celt::mdct::avx2::mdct_fwd_pre_rotate(&f, trig, st.bitrev, f2.as_mut_ptr() as *mut f32, n4, scale)
        };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        // SAFETY: Cpx is repr(C) of two f32, so f2[..n4] is 2 * n4 floats.
        let f2f = unsafe { std::slice::from_raw_parts_mut(f2.as_mut_ptr() as *mut f32, 2 * n4) };
        pre_start = crate::celt::mdct::imdct_neon::mdct_fwd_pre_rotate::<F>(&f, trig, st.bitrev, f2f, n4, scale);
    }
    for i in pre_start..n4 {
        let (t0, t1) = (trig[2 * i + 1], trig[2 * i]);
        let (re, im) = (f[2 * i], f[2 * i + 1]);
        let yr = mad::<F>(re, t0, -(im * t1));
        let yi = mad::<F>(im, t0, re * t1);
        f2[st.bitrev[i] as usize] = Cpx { r: yr * scale, i: yi * scale };
    }
    fft_impl(&st, &mut f2[..n4]);
    // Post-rotation
    #[allow(unused_mut)]
    let mut post_start = 0usize;
    #[cfg(target_arch = "x86_64")]
    if !F && stride == 1 && crate::arch::cpu::avx2() {
        // SAFETY: Cpx is repr(C) of two f32; `out` holds at least n2 floats.
        let f2f = unsafe { std::slice::from_raw_parts(f2.as_ptr() as *const f32, 2 * n4) };
        post_start = unsafe { crate::celt::mdct::avx2::mdct_fwd_post_rotate(f2f, trig, out, n2, n4) };
    }
    #[cfg(target_arch = "aarch64")]
    if stride == 1 && crate::arch::cpu::neon() {
        // SAFETY: Cpx is repr(C) of two f32.
        let f2f = unsafe { std::slice::from_raw_parts(f2.as_ptr() as *const f32, 2 * n4) };
        post_start = crate::celt::mdct::imdct_neon::mdct_fwd_post_rotate::<F>(f2f, trig, out, n2, n4);
    }
    let mut yp1 = 2 * stride * post_start;
    let mut yp2 = stride * (n2 - 1) - 2 * stride * post_start;
    for i in post_start..n4 - post_start {
        let (t0, t1) = (trig[2 * i + 1], trig[2 * i]);
        let fp = f2[i];
        out[yp1] = mad::<F>(fp.i, t1, -(fp.r * t0));
        out[yp2] = mad::<F>(fp.r, t1, fp.i * t0);
        yp1 += 2 * stride;
        yp2 = yp2.wrapping_sub(2 * stride);
    }
}

/// `opus_fft_c` on the 480-point FFT of the 48 kHz mode (`kfft[0]`), used by
/// the tonality analysis. `input` and `out` hold 480 points.
pub fn opus_fft480(input: &[Cpx], out: &mut [Cpx]) {
    let st = fft_state(0);
    for i in 0..st.nfft {
        let r = st.bitrev[i] as usize;
        out[r] = Cpx { r: FFT0_SCALE * input[i].r, i: FFT0_SCALE * input[i].i };
    }
    fft_impl(&st, &mut out[..st.nfft]);
}

#[cfg(test)]
mod fft_tests {
    use super::*;

    /// All stages through the scalar butterflies (`F`: stock arm64's fused ones).
    fn fft_scalar<const F: bool>(st: &FftState, fout: &mut [Cpx]) {
        let shift = if st.shift > 0 { st.shift as usize } else { 0 };
        let mut fstride = [0usize; 9];
        fstride[0] = 1;
        let mut l = 0;
        let mut m;
        loop {
            let p = st.factors[2 * l] as usize;
            m = st.factors[2 * l + 1] as usize;
            fstride[l + 1] = fstride[l] * p;
            l += 1;
            if m == 1 {
                break;
            }
        }
        m = st.factors[2 * l - 1] as usize;
        for i in (0..l).rev() {
            let m2 = if i != 0 { st.factors[2 * i - 1] as usize } else { 1 };
            let fs = fstride[i] << shift;
            match st.factors[2 * i] {
                2 => bfly2(fout, fstride[i]),
                4 => bfly4::<F>(fout, fs, m, fstride[i], m2),
                3 => bfly3::<F>(fout, fs, m, fstride[i], m2),
                5 => bfly5::<F>(fout, fs, m, fstride[i], m2),
                _ => unreachable!(),
            }
            m = m2;
        }
    }

    /// The NEON inverse-MDCT pre-rotation (stride 1) plus the scalar remainder equals the scalar loop.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn mdct_pre_rotate_neon_matches_scalar() {
        let mut seed = 5u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * if seed.is_multiple_of(5) { 1e4 } else { 2.0 }
        };
        for shift in 0..4usize {
            let mut n = 1920usize;
            let mut trig_off = 0usize;
            for _ in 0..shift {
                n >>= 1;
                trig_off += n;
            }
            let (n2, n4) = (n >> 1, n >> 2);
            let trig = &MDCT_TRIG[trig_off..];
            let st = fft_state(shift);
            for in_off in [0usize, 3] {
                let input: Vec<f32> = (0..in_off + n2 + 4).map(|_| rnd()).collect();
                let mut want = vec![0f32; n2];
                for i in 0..n4 {
                    let rev = st.bitrev[i] as usize;
                    let x1 = input[in_off + 2 * i];
                    let x2 = input[in_off + n2 - 1 - 2 * i];
                    want[2 * rev + 1] = x2 * trig[2 * i + 1] + x1 * trig[2 * i];
                    want[2 * rev] = x1 * trig[2 * i + 1] - x2 * trig[2 * i];
                }
                let mut got = vec![0f32; n2];
                let start =
                    crate::celt::mdct::imdct_neon::mdct_pre_rotate::<false>(&input, in_off, 1, trig, st.bitrev, &mut got, n2, n4);
                assert!(start > 0 || n4 < 4);
                for i in start..n4 {
                    let rev = st.bitrev[i] as usize;
                    let x1 = input[in_off + 2 * i];
                    let x2 = input[in_off + n2 - 1 - 2 * i];
                    got[2 * rev + 1] = x2 * trig[2 * i + 1] + x1 * trig[2 * i];
                    got[2 * rev] = x1 * trig[2 * i + 1] - x2 * trig[2 * i];
                }
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "shift {shift} in_off {in_off}");
            }
        }
    }

    /// The dispatched FFT (SIMD butterflies where there are any) against the scalar stages, every
    /// CELT size, in exact mode and, on aarch64, stock arm64 mode.
    #[test]
    fn fft_impl_matches_scalar() {
        let mut seed = 21u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * if seed.is_multiple_of(7) { 3e4 } else { 2.0 }
        };
        for k in 0..4 {
            let st = fft_state(k);
            for _ in 0..4 {
                let x: Vec<Cpx> = (0..st.nfft).map(|_| Cpx { r: rnd(), i: rnd() }).collect();
                let bits = |v: &[Cpx]| v.iter().flat_map(|c| [c.r.to_bits(), c.i.to_bits()]).collect::<Vec<_>>();
                let (mut a, mut b) = (x.clone(), x.clone());
                fft_impl(&st, &mut a);
                fft_scalar::<false>(&st, &mut b);
                assert_eq!(bits(&a), bits(&b), "exact nfft {}", st.nfft);
                #[cfg(target_arch = "aarch64")]
                {
                    let _g = crate::arch::stock_x86::ModeGuard::new(crate::arch::stock_x86::KernelMode::Stock);
                    let (mut a, mut b) = (x.clone(), x.clone());
                    fft_impl(&st, &mut a);
                    fft_scalar::<true>(&st, &mut b);
                    assert_eq!(bits(&a), bits(&b), "stock nfft {}", st.nfft);
                }
            }
        }
    }
}
