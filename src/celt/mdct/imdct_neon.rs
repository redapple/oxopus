//! NEON counterparts of the (I)MDCT and comb-filter kernels in `fft_avx2.rs`,
//! bit-identical to the scalar code (separate multiply and add, no FMLA).
//! Each returns how many iterations it did; the caller finishes in scalar code.

use std::arch::aarch64::*;

#[inline(always)]
unsafe fn rev(v: float32x4_t) -> float32x4_t {
    let v = vrev64q_f32(v);
    vextq_f32::<2>(v, v)
}

/// `acc + a * b`: separate multiply and add, or with `F` (decoder fast mode) one fused `fmla`.
#[inline(always)]
unsafe fn fmadd<const F: bool>(acc: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
    if F {
        vfmaq_f32(acc, a, b)
    } else {
        vaddq_f32(acc, vmulq_f32(a, b))
    }
}

/// `acc - a * b`, fused with `F`.
#[inline(always)]
unsafe fn fmsub<const F: bool>(acc: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
    if F {
        vfmsq_f32(acc, a, b)
    } else {
        vsubq_f32(acc, vmulq_f32(a, b))
    }
}

/// Eight consecutive floats, de-interleaved: `.0` the even positions, `.1` the odd ones.
#[inline(always)]
fn ld2(s: &[f32]) -> float32x4x2_t {
    let s = &s[..8];
    // SAFETY: NEON is baseline; `s` holds 8 floats.
    unsafe { vld2q_f32(s.as_ptr()) }
}

/// The odd positions of eight consecutive floats, last first: `[s7, s5, s3, s1]` (the stream
/// that the scalar fold walks downwards in steps of 2, ending at `s7`).
#[inline(always)]
fn ld2_rev_odd(s: &[f32]) -> float32x4_t {
    // SAFETY: NEON is baseline.
    unsafe { rev(ld2(s).1) }
}

/// `a * b + c`, with `F` fused as `fma(a, b, c)` (`c` is a product or its negation, rounded).
#[inline(always)]
unsafe fn mad<const F: bool>(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
    if F {
        vfmaq_f32(c, a, b)
    } else {
        vaddq_f32(vmulq_f32(a, b), c)
    }
}

/// Forward MDCT fold, first loop (the window overlap at the start), 4 iterations per step, up to
/// `i1`. Same operations as `mdct::fold_head`: `f[2i] = x[h+2i+n2]*w[h-1-2i] + x[xp2]*w[h+2i]`,
/// `f[2i+1] = x[h+2i]*w[h+2i] - x[h-1-2i]*w[h-1-2i]` with `xp2 = n2-1+h-2i`. Returns the first
/// iteration not done.
pub fn fold_head<const F: bool>(x: &[f32], f: &mut [f32], w: &[f32], n2: usize, h: usize, i1: usize) -> usize {
    assert!(f.len() >= 2 * i1 && h >= 2 * i1 && w.len() >= h + 2 * i1);
    let mut i = 0;
    // SAFETY: NEON is baseline; the loads and the store are bounds-checked slices.
    unsafe {
        while i + 4 <= i1 {
            let a = ld2(&x[h + n2 + 2 * i..]).0;
            let c = ld2(&x[h + 2 * i..]).0;
            let b = ld2_rev_odd(&x[n2 + h - 2 * i - 8..]);
            let d = ld2_rev_odd(&x[h - 2 * i - 8..]);
            let p = ld2(&w[h + 2 * i..]).0;
            let q = ld2_rev_odd(&w[h - 2 * i - 8..]);
            let even = mad::<F>(a, q, vmulq_f32(b, p));
            let odd = mad::<F>(c, p, vnegq_f32(vmulq_f32(d, q)));
            vst2q_f32(f[2 * i..2 * i + 8].as_mut_ptr(), float32x4x2_t(even, odd));
            i += 4;
        }
    }
    i
}

/// Forward MDCT fold, middle loop (`f[2i] = x[n2-1+h-2i]`, `f[2i+1] = x[h+2i]`), 4 iterations per
/// step in `i0..i1`. Returns the first iteration not done.
pub fn fold_mid(x: &[f32], f: &mut [f32], n2: usize, h: usize, i0: usize, i1: usize) -> usize {
    assert!(f.len() >= 2 * i1);
    let mut i = i0;
    // SAFETY: NEON is baseline; the loads and the store are bounds-checked slices.
    unsafe {
        while i + 4 <= i1 {
            let b = ld2_rev_odd(&x[n2 + h - 2 * i - 8..]);
            let c = ld2(&x[h + 2 * i..]).0;
            vst2q_f32(f[2 * i..2 * i + 8].as_mut_ptr(), float32x4x2_t(b, c));
            i += 4;
        }
    }
    i
}

/// Forward MDCT fold, last loop (the window overlap at the end), 4 iterations per step in
/// `tail_start..n4`; `w[2j]` and `w[overlap-1-2j]` with `j = i - tail_start`. Same operations as
/// `mdct::fold_tail`: `f[2i] = -x[xp1-n2]*w1 + x[xp2]*w2`, `f[2i+1] = x[xp1]*w2 + x[xp2+n2]*w1`.
/// Returns the first iteration not done.
pub fn fold_tail<const F: bool>(
    x: &[f32],
    f: &mut [f32],
    w: &[f32],
    n2: usize,
    h: usize,
    tail_start: usize,
    n4: usize,
) -> usize {
    let overlap = w.len();
    assert!(f.len() >= 2 * n4 && h + 2 * tail_start >= n2);
    let mut i = tail_start;
    // SAFETY: NEON is baseline; the loads and the store are bounds-checked slices.
    unsafe {
        while i + 4 <= n4 {
            let j = i - tail_start;
            let e = ld2(&x[h + 2 * i - n2..]).0;
            let g = ld2(&x[h + 2 * i..]).0;
            let fv = ld2_rev_odd(&x[n2 + h - 2 * i - 8..]);
            let hv = ld2_rev_odd(&x[2 * n2 + h - 2 * i - 8..]);
            let w1 = ld2(&w[2 * j..]).0;
            let w2 = ld2_rev_odd(&w[overlap - 2 * j - 8..]);
            let even = mad::<F>(vnegq_f32(e), w1, vmulq_f32(fv, w2));
            let odd = mad::<F>(g, w2, vmulq_f32(hv, w1));
            vst2q_f32(f[2 * i..2 * i + 8].as_mut_ptr(), float32x4x2_t(even, odd));
            i += 4;
        }
    }
    i
}

/// MDCT post-rotation from both ends (`F`: decoder fast mode, the sums fused).
pub fn mdct_post_rotate<const F: bool>(yp: &mut [f32], trig: &[f32], n2: usize, n4: usize) -> usize {
    assert!(yp.len() >= n2 && trig.len() >= n2 && n2 == 2 * n4);
    // SAFETY: NEON is baseline; blocks of 8 floats at 2i and n2-8-2i are in
    // bounds and disjoint while i + 4 <= n4 / 2.
    unsafe {
        let y = yp.as_mut_ptr();
        let t = trig.as_ptr();
        let mut i = 0;
        while i + 4 <= n4 / 2 {
            let f = y.add(2 * i);
            let b = y.add(n2 - 8 - 2 * i);
            let float32x4x2_t(im0, re0) = vld2q_f32(f);
            let float32x4x2_t(t0, t1) = vld2q_f32(t.add(2 * i));
            let float32x4x2_t(im1, re1) = vld2q_f32(b);
            let float32x4x2_t(u0, u1) = vld2q_f32(t.add(n2 - 8 - 2 * i));
            let yr0 = fmadd::<F>(vmulq_f32(re0, t1), im0, t0);
            let yi0 = fmsub::<F>(vmulq_f32(re0, t0), im0, t1);
            let yr1 = fmadd::<F>(vmulq_f32(re1, u1), im1, u0);
            let yi1 = fmsub::<F>(vmulq_f32(re1, u0), im1, u1);
            vst2q_f32(f, float32x4x2_t(yr0, rev(yi1)));
            vst2q_f32(b, float32x4x2_t(yr1, rev(yi0)));
            i += 4;
        }
        i
    }
}

/// Inverse MDCT pre-rotation (stride 1) of 4 complex values per step, scattered to the bit-reversed
/// slots: with `x1 = input[in_off + 2i]`, `x2 = input[in_off + n2 - 1 - 2i]`,
/// `yp[2r + 1] = x2*t1 + x1*t0` and `yp[2r] = x1*t1 - x2*t0` (`r = bitrev[i]`). Returns 0 for
/// `stride != 1` (short blocks), which the scalar loop does.
pub fn mdct_pre_rotate<const F: bool>(
    input: &[f32],
    in_off: usize,
    stride: usize,
    trig: &[f32],
    bitrev: &[i16],
    yp: &mut [f32],
    n2: usize,
    n4: usize,
) -> usize {
    if stride != 1 {
        return 0;
    }
    assert!(input.len() >= in_off + n2 && trig.len() >= n2 && bitrev.len() >= n4 && yp.len() >= n2 && n2 == 2 * n4);
    // SAFETY: NEON is baseline; for i + 4 <= n4 the loads read input[in_off + 2i .. + 8] and
    // input[in_off + n2 - 8 - 2i .. + 8] (both inside in_off..in_off + n2) and trig[2i .. 2i + 8];
    // every store goes to yp[2r .. 2r + 2] with r = bitrev[..] < n4 (asserted below).
    unsafe {
        let o = yp.as_mut_ptr();
        let mut i = 0;
        while i + 4 <= n4 {
            let float32x4x2_t(x1, _) = vld2q_f32(input.as_ptr().add(in_off + 2 * i));
            let float32x4x2_t(_, xo) = vld2q_f32(input.as_ptr().add(in_off + n2 - 8 - 2 * i));
            let x2 = rev(xo);
            let float32x4x2_t(t0, t1) = vld2q_f32(trig.as_ptr().add(2 * i));
            let yr = fmadd::<F>(vmulq_f32(x2, t1), x1, t0);
            let yi = fmsub::<F>(vmulq_f32(x1, t1), x2, t0);
            let z0 = vzip1q_f32(yi, yr);
            let z1 = vzip2q_f32(yi, yr);
            let r: [usize; 4] = std::array::from_fn(|k| bitrev[i + k] as usize);
            assert!(r.iter().all(|&v| v < n4));
            vst1_f32(o.add(2 * r[0]), vget_low_f32(z0));
            vst1_f32(o.add(2 * r[1]), vget_high_f32(z0));
            vst1_f32(o.add(2 * r[2]), vget_low_f32(z1));
            vst1_f32(o.add(2 * r[3]), vget_high_f32(z1));
            i += 4;
        }
        i
    }
}

/// Forward MDCT pre-rotation of 4 complex values per step, scaled and scattered to the
/// bit-reversed slots: `f2[bitrev[i]] = ((re*t0 - im*t1)*scale, (im*t0 + re*t1)*scale)`.
pub fn mdct_fwd_pre_rotate<const F: bool>(
    f: &[f32],
    trig: &[f32],
    bitrev: &[i16],
    f2: &mut [f32],
    n4: usize,
    scale: f32,
) -> usize {
    assert!(f.len() >= 2 * n4 && trig.len() >= 2 * n4 && bitrev.len() >= n4 && f2.len() >= 2 * n4);
    // SAFETY: NEON is baseline; reads 8 floats at 2i with i + 4 <= n4; every store goes to
    // f2[2r .. 2r + 2] with r = bitrev[..] < n4 (asserted below).
    unsafe {
        let sc = vdupq_n_f32(scale);
        let o = f2.as_mut_ptr();
        let mut i = 0;
        while i + 4 <= n4 {
            let float32x4x2_t(re, im) = vld2q_f32(f.as_ptr().add(2 * i));
            let float32x4x2_t(t1, t0) = vld2q_f32(trig.as_ptr().add(2 * i));
            let (yr, yi) = if F {
                // stock arm64: `fma(re, t0, -(im*t1))` and `fma(im, t0, re*t1)`, as the scalar loop
                (
                    vmulq_f32(vfmaq_f32(vnegq_f32(vmulq_f32(im, t1)), re, t0), sc),
                    vmulq_f32(vfmaq_f32(vmulq_f32(re, t1), im, t0), sc),
                )
            } else {
                (
                    vmulq_f32(vsubq_f32(vmulq_f32(re, t0), vmulq_f32(im, t1)), sc),
                    vmulq_f32(vaddq_f32(vmulq_f32(im, t0), vmulq_f32(re, t1)), sc),
                )
            };
            let z0 = vzip1q_f32(yr, yi);
            let z1 = vzip2q_f32(yr, yi);
            let r: [usize; 4] = std::array::from_fn(|k| bitrev[i + k] as usize);
            assert!(r.iter().all(|&v| v < n4));
            vst1_f32(o.add(2 * r[0]), vget_low_f32(z0));
            vst1_f32(o.add(2 * r[1]), vget_high_f32(z0));
            vst1_f32(o.add(2 * r[2]), vget_low_f32(z1));
            vst1_f32(o.add(2 * r[3]), vget_high_f32(z1));
            i += 4;
        }
        i
    }
}

/// Forward MDCT post-rotation (stride 1) from both ends: `out[2i] = im*t1 - re*t0` and
/// `out[n2 - 1 - 2i] = re*t1 + im*t0`; blocks of 4 at `i` and at `n4 - 4 - i`.
pub fn mdct_fwd_post_rotate<const F: bool>(f2: &[f32], trig: &[f32], out: &mut [f32], n2: usize, n4: usize) -> usize {
    assert!(f2.len() >= n2 && trig.len() >= n2 && out.len() >= n2 && n2 == 2 * n4);
    // SAFETY: NEON is baseline; the blocks of 8 floats at 2i and 2j = n2 - 8 - 2i are in bounds
    // and disjoint while i + 4 <= n4 / 2.
    unsafe {
        let o = out.as_mut_ptr();
        let rot = |i: usize| {
            let float32x4x2_t(re, im) = vld2q_f32(f2.as_ptr().add(2 * i));
            let float32x4x2_t(t1, t0) = vld2q_f32(trig.as_ptr().add(2 * i));
            if F {
                // `fma(im, t1, -(re*t0))` and `fma(re, t1, im*t0)`
                (vfmaq_f32(vnegq_f32(vmulq_f32(re, t0)), im, t1), vfmaq_f32(vmulq_f32(im, t0), re, t1))
            } else {
                (vsubq_f32(vmulq_f32(im, t1), vmulq_f32(re, t0)), vaddq_f32(vmulq_f32(re, t1), vmulq_f32(im, t0)))
            }
        };
        let mut i = 0;
        while i + 4 <= n4 / 2 {
            let j = n4 - 4 - i;
            let (a1, a2) = rot(i);
            let (b1, b2) = rot(j);
            vst2q_f32(o.add(2 * i), float32x4x2_t(a1, rev(b2)));
            vst2q_f32(o.add(2 * j), float32x4x2_t(b1, rev(a2)));
            i += 4;
        }
        i
    }
}

/// TDAC mirror over the first `overlap` samples.
pub fn mdct_mirror<const F: bool>(out: &mut [f32], window: &[f32], overlap: usize) -> usize {
    assert!(out.len() >= overlap && window.len() >= overlap);
    // SAFETY: both blocks stay inside [0, overlap) and are disjoint.
    unsafe {
        let o = out.as_mut_ptr();
        let w = window.as_ptr();
        let mut i = 0;
        while i + 4 <= overlap / 2 {
            let x2 = vld1q_f32(o.add(i));
            let x1 = rev(vld1q_f32(o.add(overlap - 4 - i)));
            let wp1 = vld1q_f32(w.add(i));
            let wp2 = rev(vld1q_f32(w.add(overlap - 4 - i)));
            let a = fmsub::<F>(vmulq_f32(x2, wp2), x1, wp1);
            let b = fmadd::<F>(vmulq_f32(x2, wp1), x1, wp2);
            vst1q_f32(o.add(i), a);
            vst1q_f32(o.add(overlap - 4 - i), rev(b));
            i += 4;
        }
        i
    }
}

/// `comb_filter_const` over `buf[o..o + n]` in place; period `t >= 15`, so a
/// block of 4 only reads samples that are already final.
pub fn comb_const<const F: bool>(buf: &mut [f32], o: usize, n: usize, t: usize, g10: f32, g11: f32, g12: f32) -> usize {
    assert!(t >= 6 && o >= t + 2 && o + n <= buf.len());
    // SAFETY: reads span o+k-t-2 .. o+k-t+6 < o+k, all inside `buf`.
    unsafe {
        let p = buf.as_mut_ptr();
        let (a0, a1, a2) = (vdupq_n_f32(g10), vdupq_n_f32(g11), vdupq_n_f32(g12));
        let mut k = 0;
        while k + 4 <= n {
            let q = p.add(o + k - t);
            let x0 = vld1q_f32(q.add(2));
            let x1 = vld1q_f32(q.add(1));
            let x2 = vld1q_f32(q);
            let x3 = vld1q_f32(q.sub(1));
            let x4 = vld1q_f32(q.sub(2));
            let mut y = fmadd::<F>(vld1q_f32(p.add(o + k)), a0, x2);
            y = fmadd::<F>(y, a1, vaddq_f32(x1, x3));
            y = fmadd::<F>(y, a2, vaddq_f32(x0, x4));
            vst1q_f32(p.add(o + k), y);
            k += 4;
        }
        k
    }
}

/// Cross-faded part of `comb_filter` (first `overlap` samples).
pub fn comb_overlap<const F: bool>(
    buf: &mut [f32],
    off: usize,
    overlap: usize,
    t0: usize,
    t1: usize,
    g: [f32; 6],
    window: &[f32],
) -> usize {
    assert!(t0 >= 6 && t1 >= 6 && off >= t0.max(t1) + 2 && off + overlap <= buf.len() && window.len() >= overlap);
    // SAFETY: as in `comb_const`, for both periods.
    unsafe {
        let p = buf.as_mut_ptr();
        let one = vdupq_n_f32(1.0);
        let [g00, g01, g02, g10, g11, g12] = g.map(|v| vdupq_n_f32(v));
        let mut i = 0;
        while i + 4 <= overlap {
            let w = vld1q_f32(window.as_ptr().add(i));
            let f = vmulq_f32(w, w);
            let nf = vsubq_f32(one, f);
            let b = p.add(off + i);
            let (q0, q1) = (b.sub(t0), b.sub(t1));
            let mut y = vld1q_f32(b);
            for (q, s, g0, g1, g2) in [(q0, nf, g00, g01, g02), (q1, f, g10, g11, g12)] {
                y = fmadd::<F>(y, vmulq_f32(s, g0), vld1q_f32(q));
                y = fmadd::<F>(y, vmulq_f32(s, g1), vaddq_f32(vld1q_f32(q.add(1)), vld1q_f32(q.sub(1))));
                y = fmadd::<F>(y, vmulq_f32(s, g2), vaddq_f32(vld1q_f32(q.add(2)), vld1q_f32(q.sub(2))));
            }
            vst1q_f32(b, y);
            i += 4;
        }
        i
    }
}

/// Decoder fast mode de-emphasis: `t = fma(coef, t, x + 1e-30)` for both channels at once (one
/// two-lane chain), `pcm = t / 32768`; `mem` holds `coef * t` as in the plain loop.
pub fn deemph_fma(x0: &[f32], x1: &[f32], pcm: &mut [f32], coef: f32, mem: [f32; 2]) -> [f32; 2] {
    let n = x0.len();
    assert!(x1.len() >= n && pcm.len() >= 2 * n);
    // SAFETY: NEON is baseline; every access is inside the asserted lengths.
    unsafe {
        let c = vdup_n_f32(coef);
        let eps = vdup_n_f32(1e-30);
        let scale = vdup_n_f32(1.0f32 / 32768.0);
        // mem = coef * t_prev: recover t_prev for the fused form.
        let mut t = vdiv_f32(vld1_f32(mem.as_ptr()), c);
        for j in 0..n {
            let x = vadd_f32(vset_lane_f32::<1>(*x1.get_unchecked(j), vdup_n_f32(*x0.get_unchecked(j))), eps);
            t = vfma_f32(x, c, t);
            vst1_f32(pcm.as_mut_ptr().add(2 * j), vmul_f32(scale, t));
        }
        let m = vmul_f32(c, t);
        [vget_lane_f32::<0>(m), vget_lane_f32::<1>(m)]
    }
}

#[cfg(test)]
mod tests {
    fn rnd(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
    }

    /// The fold kernels against the scalar loops of `mdct::mdct_forward_n`, every CELT size,
    /// fused and not.
    #[test]
    fn mdct_fold_matches_scalar() {
        mdct_fold::<false>();
        mdct_fold::<true>();
    }

    fn mdct_fold<const F: bool>() {
        use crate::celt::mdct::{fold_head, fold_mid, fold_tail};
        use crate::celt::modes::WINDOW;
        let mut seed = 11u32;
        let overlap = WINDOW.len();
        let (h, l1) = (overlap >> 1, (overlap + 3) >> 2);
        for n4 in [60usize, 120, 240, 480] {
            let n2 = 2 * n4;
            // input as long as the longest caller's: n2 + overlap, plus slack
            let x: Vec<f32> = (0..2 * n2 + overlap + 16).map(|_| rnd(&mut seed) * 1e3).collect();
            let (mid_end, tail_start) = (n4 - l1, n4 - l1);
            let mut want = vec![7f32; n2];
            fold_head::<F>(&x, &mut want, n2, h, 0, l1);
            fold_mid(&x, &mut want, n2, h, l1, mid_end);
            fold_tail::<F>(&x, &mut want, n2, h, tail_start, tail_start, n4);
            let mut got = vec![7f32; n2];
            let i = super::fold_head::<F>(&x, &mut got, &WINDOW, n2, h, l1);
            let j = super::fold_mid(&x, &mut got, n2, h, l1, mid_end);
            let k = super::fold_tail::<F>(&x, &mut got, &WINDOW, n2, h, tail_start, n4);
            assert!(i + 4 > l1 && j + 4 > mid_end && k + 4 > n4, "n4 {n4}: {i} {j} {k}");
            fold_head::<F>(&x, &mut got, n2, h, i, l1);
            fold_mid(&x, &mut got, n2, h, j, mid_end);
            fold_tail::<F>(&x, &mut got, n2, h, tail_start, k, n4);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "fold n4 {n4} F {F}"
            );
        }
    }

    /// The forward MDCT rotations against the scalar loops of `mdct::mdct_forward_n`, every CELT
    /// size, a random bit-reversal permutation.
    #[test]
    fn mdct_fwd_rotations_match_scalar() {
        mdct_fwd_rotations::<false>();
        mdct_fwd_rotations::<true>();
    }

    fn mdct_fwd_rotations<const F: bool>() {
        let mad = |a: f32, b: f32, c: f32| if F { a.mul_add(b, c) } else { a * b + c };
        let mut seed = 3u32;
        for n4 in [60usize, 120, 240, 480] {
            let n2 = 2 * n4;
            let f: Vec<f32> = (0..n2).map(|_| rnd(&mut seed) * 1e4).collect();
            let trig: Vec<f32> = (0..n2).map(|_| rnd(&mut seed)).collect();
            let mut bitrev: Vec<i16> = (0..n4 as i16).collect();
            for i in (1..n4).rev() {
                let j = (rnd(&mut seed) + 0.5).clamp(0.0, 0.999) * (i + 1) as f32;
                bitrev.swap(i, j as usize);
            }
            let scale = 0.0123f32;
            let mut got = vec![9f32; n2];
            let start = super::mdct_fwd_pre_rotate::<F>(&f, &trig, &bitrev, &mut got, n4, scale);
            let mut want = got.clone();
            for i in 0..start {
                let (t0, t1) = (trig[2 * i + 1], trig[2 * i]);
                let (re, im) = (f[2 * i], f[2 * i + 1]);
                let r = bitrev[i] as usize;
                want[2 * r] = mad(re, t0, -(im * t1)) * scale;
                want[2 * r + 1] = mad(im, t0, re * t1) * scale;
            }
            assert!(start + 4 > n4);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "pre n4 {n4}"
            );

            let mut out = vec![9f32; n2];
            let start = super::mdct_fwd_post_rotate::<F>(&f, &trig, &mut out, n2, n4);
            let mut want = vec![9f32; n2];
            let (mut yp1, mut yp2) = (0usize, n2 - 1);
            for i in 0..n4 {
                let (t0, t1) = (trig[2 * i + 1], trig[2 * i]);
                let (re, im) = (f[2 * i], f[2 * i + 1]);
                if i < start || i >= n4 - start {
                    want[yp1] = mad(im, t1, -(re * t0));
                    want[yp2] = mad(re, t1, im * t0);
                }
                yp1 += 2;
                yp2 = yp2.wrapping_sub(2);
            }
            assert!(start + 4 > n4 / 2);
            assert_eq!(
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "post n4 {n4}"
            );
        }
    }
}
