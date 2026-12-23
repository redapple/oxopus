//! NEON FFT, bit-identical to the scalar butterflies in `mdct.rs`.
//!
//! Four complex values per step, as a real and an imaginary vector. Between the stages every block
//! of four values stays split like that, `r r r r i i i i`, so only the first stage and the last
//! ([`bfly5`] in every size) shuffle. Each lane does the scalar code's float operations in its order,
//! with separate multiplies and adds (no FMLA) when `F` is false. With `F` (stock
//! arm64 mode) each lane does the fused multiply-adds of `mdct.rs`'s `bfly*::<true>`,
//! as clang contracts libopus's C butterflies, with `vfmaq`/`vfmsq` (one rounding,
//! like `f32::mul_add`). Every `m` of these radices in the CELT FFT sizes is a
//! multiple of 4.

use std::arch::aarch64::*;

use crate::celt::mdct::Cpx;
use crate::celt::modes::{TWIDDLE_IM, TWIDDLE_RE};

#[derive(Clone, Copy)]
struct V {
    r: float32x4_t,
    i: float32x4_t,
}

#[inline(always)]
unsafe fn ld(p: *const Cpx) -> V {
    V { r: vld1q_f32(p as *const f32), i: vld1q_f32((p as *const f32).add(4)) }
}
#[inline(always)]
unsafe fn st(p: *mut Cpx, v: V) {
    vst1q_f32(p as *mut f32, v.r);
    vst1q_f32((p as *mut f32).add(4), v.i);
}
/// `v` as four `Cpx`, the order outside of the FFT.
#[inline(always)]
unsafe fn st_interleaved(p: *mut Cpx, v: V) {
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
/// Twiddles of one stage, contiguous in `j` (the gather `TWIDDLE[j * k * fstride]` done once):
/// for power `k` (1 ..= radix - 1), `re[k - 1][j]` and `im[k - 1][j]`.
struct Stage {
    key: (usize, usize, usize),
    re: Vec<Vec<f32>>,
    im: Vec<Vec<f32>>,
}

fn stage(p: usize, fstride: usize, m: usize) -> &'static Stage {
    static S: std::sync::OnceLock<Vec<Stage>> = std::sync::OnceLock::new();
    let all = S.get_or_init(|| {
        crate::celt::mdct::FFT_STAGES
            .iter()
            .map(|&(p, fs, m)| {
                let idx = |k: usize| (0..m).map(move |j| j * k * fs);
                Stage {
                    key: (p, fs, m),
                    re: (1..p).map(|k| idx(k).map(|i| TWIDDLE_RE[i]).collect()).collect(),
                    im: (1..p).map(|k| idx(k).map(|i| TWIDDLE_IM[i]).collect()).collect(),
                }
            })
            .collect()
    });
    all.iter().find(|s| s.key == (p, fstride, m)).expect("fft stage")
}

/// Twiddles `j .. j + 4` of power `k` of a stage.
#[inline(always)]
unsafe fn tw(s: &Stage, k: usize, j: usize) -> V {
    V { r: vld1q_f32(s.re[k - 1].as_ptr().add(j)), i: vld1q_f32(s.im[k - 1].as_ptr().add(j)) }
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
    let sg = stage(4, fstride, m);
    // SAFETY: NEON is baseline on aarch64; `check` bounds every access.
    unsafe {
        let p = f.as_mut_ptr();
        for j in (0..m).step_by(4) {
            let (t1, t2, t3) = (tw(sg, 1, j), tw(sg, 2, j), tw(sg, 3, j));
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
    let sg = stage(3, fstride, m);
    // SAFETY: as in `bfly4`.
    unsafe {
        let p = f.as_mut_ptr();
        let epi3 = vdupq_n_f32(TWIDDLE_IM[fstride * m]);
        let half = vdupq_n_f32(0.5);
        for j in (0..m).step_by(4) {
            let (t1, t2) = (tw(sg, 1, j), tw(sg, 2, j));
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

/// The last stage: leaves the values interleaved.
pub fn bfly5<const F: bool>(f: &mut [Cpx], fstride: usize, m: usize, n: usize, mm: usize) {
    check(f, m, n, mm, 5);
    let sg = stage(5, fstride, m);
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
            let (t1, t2, t3, t4) = (tw(sg, 1, u), tw(sg, 2, u), tw(sg, 3, u), tw(sg, 4, u));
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
                st_interleaved(o, add(s0, add(s7, s8)));
                let s5 = mix(s0, s7, s8, yar, ybr);
                let s6 = V {
                    r: mad::<F>(s10.i, yai, vmulq_f32(s9.i, ybi)),
                    i: vnegq_f32(mad::<F>(s10.r, yai, vmulq_f32(s9.r, ybi))),
                };
                st_interleaved(o.add(m), sub(s5, s6));
                st_interleaved(o.add(4 * m), add(s5, s6));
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
                st_interleaved(o.add(2 * m), add(s11, s12));
                st_interleaved(o.add(3 * m), sub(s11, s12));
            }
        }
    }
}

/// The first stage: radix-4 with `m == 1` (no twiddles, no multiply: the same in exact and stock
/// arm64 mode), two groups of four per step. `vld4q_u64` puts position `k` of both groups, as
/// interleaved complex values, in vector `k`; the results are left split, one group a block.
pub fn bfly4_m1(f: &mut [Cpx], n: usize) {
    assert!(4 * n <= f.len());
    if !n.is_multiple_of(2) {
        // the last group next to an empty one
        let mut two = [Cpx::default(); 8];
        let last = &mut f[4 * (n - 1)..4 * n];
        two[..4].copy_from_slice(last);
        bfly4_m1(&mut two, 2);
        last.copy_from_slice(&two[..4]);
    }
    // SAFETY: NEON is baseline; group g covers f[4g .. 4g + 4], g + 2 <= n.
    unsafe {
        let p = f.as_mut_ptr();
        let neg_odd = vreinterpretq_u32_f32(vld1q_f32([0.0f32, -0.0, 0.0, -0.0].as_ptr()));
        let neg_even = vreinterpretq_u32_f32(vld1q_f32([-0.0f32, 0.0, -0.0, 0.0].as_ptr()));
        let flip = |v: float32x4_t, m: uint32x4_t| vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), m));
        let mut g = 0;
        while g + 2 <= n {
            let q = p.add(4 * g);
            let v = vld4q_u64(q as *const u64);
            let (f0, f1, f2, f3) = (
                vreinterpretq_f32_u64(v.0),
                vreinterpretq_f32_u64(v.1),
                vreinterpretq_f32_u64(v.2),
                vreinterpretq_f32_u64(v.3),
            );
            let s0 = vsubq_f32(f0, f2);
            let f0 = vaddq_f32(f0, f2);
            let s1 = vaddq_f32(f1, f3);
            let o2 = vsubq_f32(f0, s1);
            let o0 = vaddq_f32(f0, s1);
            // (s0.r + s1.i, s0.i - s1.r) and (s0.r - s1.i, s0.i + s1.r); a - b is a + (-b)
            let sw = vrev64q_f32(vsubq_f32(f1, f3));
            let o1 = vaddq_f32(s0, flip(sw, neg_odd));
            let o3 = vaddq_f32(s0, flip(sw, neg_even));
            let half = |a: float32x4_t, b: float32x4_t| {
                let (a, b) = (vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b));
                (vreinterpretq_f32_f64(vzip1q_f64(a, b)), vreinterpretq_f32_f64(vzip2q_f64(a, b)))
            };
            let ((a01, b01), (a23, b23)) = (half(o0, o1), half(o2, o3));
            st(q, V { r: vuzp1q_f32(a01, a23), i: vuzp2q_f32(a01, a23) });
            st(q.add(4), V { r: vuzp1q_f32(b01, b23), i: vuzp2q_f32(b01, b23) });
            g += 2;
        }
    }
}

/// Radix-2 with `m == 4` (`bfly2` of `mdct.rs`; no multiply-add, so exact and stock arm64 mode
/// alike): `a = F[0..4]`, `b = F[4..8]` as real and imaginary vectors; lane `k` of `t` is the
/// scalar `t` of position `k`.
pub fn bfly2(f: &mut [Cpx], n: usize) {
    assert!(8 * n <= f.len());
    // SAFETY: NEON is baseline; group g covers f[8g .. 8g + 8], g < n.
    unsafe {
        let p = f.as_mut_ptr();
        let tw = vdupq_n_f32(0.7071067812f32);
        let lane = |k: usize| {
            let mut m = [0u32; 4];
            m[k] = u32::MAX;
            vld1q_u32(m.as_ptr())
        };
        let (l0, l1) = (lane(0), lane(1));
        let even = vorrq_u32(l0, lane(2));
        for g in 0..n {
            let a = ld(p.add(8 * g));
            let b = ld(p.add(8 * g + 4));
            let sum = vmulq_f32(vaddq_f32(b.r, b.i), tw); // (b.r + b.i) * tw
            let dif = vmulq_f32(vsubq_f32(b.i, b.r), tw); // (b.i - b.r) * tw
                                                          // re: [b0.r, sum1, b2.i, dif3]; im: [b0.i, dif1, -b2.r, -(b3.i + b3.r) * tw]
            let tr = vbslq_f32(even, vbslq_f32(l0, b.r, b.i), vbslq_f32(l1, sum, dif));
            let ti = vbslq_f32(even, vbslq_f32(l0, b.i, vnegq_f32(b.r)), vbslq_f32(l1, dif, vnegq_f32(sum)));
            let t = V { r: tr, i: ti };
            st(p.add(8 * g + 4), sub(a, t));
            st(p.add(8 * g), add(a, t));
        }
    }
}
