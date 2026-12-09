//! NEON radix-3/4/5 butterflies, bit-identical to the scalar ones in `mdct.rs`.
//!
//! Four complex values per step, split into a real and an imaginary vector
//! (`vld2q`). Each lane does the scalar code's float operations in its order,
//! with separate multiplies and adds (no FMLA) when `F` is false. With `F` (stock
//! arm64 mode) each lane does the fused multiply-adds of `mdct.rs`'s `bfly*::<true>`,
//! as clang contracts libopus's C butterflies, with `vfmaq`/`vfmsq` (one rounding,
//! like `f32::mul_add`). Every `m` of these radices in the CELT FFT sizes is a
//! multiple of 4.

use std::arch::aarch64::*;

use crate::mdct::Cpx;
use crate::modes::{TWIDDLE_IM, TWIDDLE_RE};

#[derive(Clone, Copy)]
struct V {
    r: float32x4_t,
    i: float32x4_t,
}

#[inline(always)]
unsafe fn ld(p: *const Cpx) -> V {
    let v = vld2q_f32(p as *const f32);
    V { r: v.0, i: v.1 }
}
#[inline(always)]
unsafe fn st(p: *mut Cpx, v: V) {
    vst2q_f32(p as *mut f32, float32x4x2_t(v.r, v.i));
}
#[inline(always)]
unsafe fn add(a: V, b: V) -> V {
    V { r: vaddq_f32(a.r, b.r), i: vaddq_f32(a.i, b.i) }
}
#[inline(always)]
unsafe fn sub(a: V, b: V) -> V {
    V { r: vsubq_f32(a.r, b.r), i: vsubq_f32(a.i, b.i) }
}
/// `a * b + c`, fused when `F`.
#[inline(always)]
unsafe fn mad<const F: bool>(a: float32x4_t, b: float32x4_t, c: float32x4_t) -> float32x4_t {
    if F {
        vfmaq_f32(c, a, b)
    } else {
        vaddq_f32(vmulq_f32(a, b), c)
    }
}
/// `C_MUL`: `a.r*b.r - a.i*b.i`, `a.r*b.i + a.i*b.r`; with `F` the left products fused.
#[inline(always)]
unsafe fn cmul<const F: bool>(a: V, b: V) -> V {
    if F {
        V { r: vfmaq_f32(vnegq_f32(vmulq_f32(a.i, b.i)), a.r, b.r), i: vfmaq_f32(vmulq_f32(a.i, b.r), a.r, b.i) }
    } else {
        V {
            r: vsubq_f32(vmulq_f32(a.r, b.r), vmulq_f32(a.i, b.i)),
            i: vaddq_f32(vmulq_f32(a.r, b.i), vmulq_f32(a.i, b.r)),
        }
    }
}
/// Twiddles `j, j+1, j+2, j+3` times `step`.
#[inline(always)]
unsafe fn tw(j: usize, step: usize) -> V {
    let k = [j * step, (j + 1) * step, (j + 2) * step, (j + 3) * step];
    let r = k.map(|k| TWIDDLE_RE[k]);
    let i = k.map(|k| TWIDDLE_IM[k]);
    V { r: vld1q_f32(r.as_ptr()), i: vld1q_f32(i.as_ptr()) }
}
/// `(a.r + b.i, a.i - b.r)`.
#[inline(always)]
unsafe fn add_mj(a: V, b: V) -> V {
    V { r: vaddq_f32(a.r, b.i), i: vsubq_f32(a.i, b.r) }
}
/// `(a.r - b.i, a.i + b.r)`.
#[inline(always)]
unsafe fn add_pj(a: V, b: V) -> V {
    V { r: vsubq_f32(a.r, b.i), i: vaddq_f32(a.i, b.r) }
}

fn check(f: &[Cpx], m: usize, n: usize, mm: usize, p: usize) {
    assert!(m.is_multiple_of(4) && (n == 0 || (n - 1) * mm + p * m <= f.len()));
}

pub fn bfly4<const F: bool>(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    check(f, m, n, mm, 4);
    // SAFETY: NEON is baseline on aarch64; `check` bounds every access.
    unsafe {
        let p = f.as_mut_ptr();
        for j in (0..m).step_by(4) {
            let (t1, t2, t3) = (tw(j, fstride), tw(j, 2 * fstride), tw(j, 3 * fstride));
            for i in 0..n {
                let o = p.add(i * mm + j);
                let s0 = cmul::<F>(ld(o.add(m)), t1);
                let s1 = cmul::<F>(ld(o.add(2 * m)), t2);
                let s2 = cmul::<F>(ld(o.add(3 * m)), t3);
                let f0 = ld(o);
                let s5 = sub(f0, s1);
                let f0 = add(f0, s1);
                let s3 = add(s0, s2);
                let s4 = sub(s0, s2);
                st(o.add(2 * m), sub(f0, s3));
                st(o, add(f0, s3));
                st(o.add(m), add_mj(s5, s4));
                st(o.add(3 * m), add_pj(s5, s4));
            }
        }
    }
}

pub fn bfly3<const F: bool>(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    check(f, m, n, mm, 3);
    // SAFETY: as in `bfly4`.
    unsafe {
        let p = f.as_mut_ptr();
        let epi3 = vdupq_n_f32(TWIDDLE_IM[fstride * m]);
        let half = vdupq_n_f32(0.5);
        for j in (0..m).step_by(4) {
            let (t1, t2) = (tw(j, fstride), tw(j, 2 * fstride));
            for i in 0..n {
                let o = p.add(i * mm + j);
                let s1 = cmul::<F>(ld(o.add(m)), t1);
                let s2 = cmul::<F>(ld(o.add(2 * m)), t2);
                let s3 = add(s1, s2);
                let d = sub(s1, s2);
                let s0 = V { r: vmulq_f32(d.r, epi3), i: vmulq_f32(d.i, epi3) };
                let f0 = ld(o);
                // `f0 - s3 * 0.5`: `fma(-s3, 0.5, f0)` with `F` (`vfmsq` negates the product exactly)
                let fm = if F {
                    V { r: vfmsq_f32(f0.r, s3.r, half), i: vfmsq_f32(f0.i, s3.i, half) }
                } else {
                    V { r: vsubq_f32(f0.r, vmulq_f32(s3.r, half)), i: vsubq_f32(f0.i, vmulq_f32(s3.i, half)) }
                };
                st(o, add(f0, s3));
                st(o.add(2 * m), add_mj(fm, s0));
                st(o.add(m), add_pj(fm, s0));
            }
        }
    }
}

pub fn bfly5<const F: bool>(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    check(f, m, n, mm, 5);
    // SAFETY: as in `bfly4`.
    unsafe {
        let p = f.as_mut_ptr();
        let yar = vdupq_n_f32(TWIDDLE_RE[fstride * m]);
        let yai = vdupq_n_f32(TWIDDLE_IM[fstride * m]);
        let ybr = vdupq_n_f32(TWIDDLE_RE[fstride * 2 * m]);
        let ybi = vdupq_n_f32(TWIDDLE_IM[fstride * 2 * m]);
        // s0 + (s7 * a + s8 * b), per component (only the inner sum fused with `F`)
        let mix = |s0: V, s7: V, s8: V, a: float32x4_t, b: float32x4_t| V {
            r: vaddq_f32(s0.r, mad::<F>(s7.r, a, vmulq_f32(s8.r, b))),
            i: vaddq_f32(s0.i, mad::<F>(s7.i, a, vmulq_f32(s8.i, b))),
        };
        for u in (0..m).step_by(4) {
            let t1 = tw(u, fstride);
            let t2 = tw(u, 2 * fstride);
            let t3 = tw(u, 3 * fstride);
            let t4 = tw(u, 4 * fstride);
            for i in 0..n {
                let o = p.add(i * mm + u);
                let s0 = ld(o);
                let s1 = cmul::<F>(ld(o.add(m)), t1);
                let s2 = cmul::<F>(ld(o.add(2 * m)), t2);
                let s3 = cmul::<F>(ld(o.add(3 * m)), t3);
                let s4 = cmul::<F>(ld(o.add(4 * m)), t4);
                let s7 = add(s1, s4);
                let s10 = sub(s1, s4);
                let s8 = add(s2, s3);
                let s9 = sub(s2, s3);
                st(o, add(s0, add(s7, s8)));
                let s5 = mix(s0, s7, s8, yar, ybr);
                let s6 = V {
                    r: mad::<F>(s10.i, yai, vmulq_f32(s9.i, ybi)),
                    i: vnegq_f32(mad::<F>(s10.r, yai, vmulq_f32(s9.r, ybi))),
                };
                st(o.add(m), sub(s5, s6));
                st(o.add(4 * m), add(s5, s6));
                let s11 = mix(s0, s7, s8, ybr, yar);
                let s12 = if F {
                    V {
                        r: vfmaq_f32(vnegq_f32(vmulq_f32(s10.i, ybi)), s9.i, yai),
                        i: vfmaq_f32(vnegq_f32(vmulq_f32(s9.r, yai)), s10.r, ybi),
                    }
                } else {
                    V {
                        r: vsubq_f32(vmulq_f32(s9.i, yai), vmulq_f32(s10.i, ybi)),
                        i: vsubq_f32(vmulq_f32(s10.r, ybi), vmulq_f32(s9.r, yai)),
                    }
                };
                st(o.add(2 * m), add(s11, s12));
                st(o.add(3 * m), sub(s11, s12));
            }
        }
    }
}
