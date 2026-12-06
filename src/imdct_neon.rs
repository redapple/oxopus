//! NEON counterparts of the IMDCT and comb-filter kernels in `fft_avx2.rs`,
//! bit-identical to the scalar code (separate multiply and add, no FMLA).
//! Each returns how many iterations it did; the caller finishes in scalar code.

use std::arch::aarch64::*;

#[inline(always)]
unsafe fn rev(v: float32x4_t) -> float32x4_t {
    let v = vrev64q_f32(v);
    vextq_f32::<2>(v, v)
}

/// MDCT post-rotation from both ends.
pub fn mdct_post_rotate(yp: &mut [f32], trig: &[f32], n2: usize, n4: usize) -> usize {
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
            let yr0 = vaddq_f32(vmulq_f32(re0, t1), vmulq_f32(im0, t0));
            let yi0 = vsubq_f32(vmulq_f32(re0, t0), vmulq_f32(im0, t1));
            let yr1 = vaddq_f32(vmulq_f32(re1, u1), vmulq_f32(im1, u0));
            let yi1 = vsubq_f32(vmulq_f32(re1, u0), vmulq_f32(im1, u1));
            vst2q_f32(f, float32x4x2_t(yr0, rev(yi1)));
            vst2q_f32(b, float32x4x2_t(yr1, rev(yi0)));
            i += 4;
        }
        i
    }
}

/// TDAC mirror over the first `overlap` samples.
pub fn mdct_mirror(out: &mut [f32], window: &[f32], overlap: usize) -> usize {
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
            let a = vsubq_f32(vmulq_f32(x2, wp2), vmulq_f32(x1, wp1));
            let b = vaddq_f32(vmulq_f32(x2, wp1), vmulq_f32(x1, wp2));
            vst1q_f32(o.add(i), a);
            vst1q_f32(o.add(overlap - 4 - i), rev(b));
            i += 4;
        }
        i
    }
}

/// `comb_filter_const` over `buf[o..o + n]` in place; period `t >= 15`, so a
/// block of 4 only reads samples that are already final.
pub fn comb_const(buf: &mut [f32], o: usize, n: usize, t: usize, g10: f32, g11: f32, g12: f32) -> usize {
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
            let mut y = vaddq_f32(vld1q_f32(p.add(o + k)), vmulq_f32(a0, x2));
            y = vaddq_f32(y, vmulq_f32(a1, vaddq_f32(x1, x3)));
            y = vaddq_f32(y, vmulq_f32(a2, vaddq_f32(x0, x4)));
            vst1q_f32(p.add(o + k), y);
            k += 4;
        }
        k
    }
}

/// Cross-faded part of `comb_filter` (first `overlap` samples).
pub fn comb_overlap(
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
                y = vaddq_f32(y, vmulq_f32(vmulq_f32(s, g0), vld1q_f32(q)));
                y = vaddq_f32(y, vmulq_f32(vmulq_f32(s, g1), vaddq_f32(vld1q_f32(q.add(1)), vld1q_f32(q.sub(1)))));
                y = vaddq_f32(y, vmulq_f32(vmulq_f32(s, g2), vaddq_f32(vld1q_f32(q.add(2)), vld1q_f32(q.sub(2)))));
            }
            vst1q_f32(b, y);
            i += 4;
        }
        i
    }
}
