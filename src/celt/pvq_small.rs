//! `op_pvq_search_c` for the short vectors that make up most of a frame, all in registers.
//!
//! The search returns pulse counts and their energy, a whole number: its float sums only take part
//! in decisions (`arch/bound.rs`), the rounded first guess and which position gets the next pulse.
//! So the sums are taken in lanes, and a call where any decision was too close to be sure of what
//! libopus's serial code does returns `None` for the port to do. That is found out once at the end:
//! no branch depends on the data between the pulses. Exact and stock arm64 mode share this code.

/// Longest vector taken.
pub(crate) const MAX_N: usize = 24;

/// Relative margin of a decision. The sums of the first guess are at most `2 * 24 * 2^-24` =
/// 2.9e-6 from the serial ones, the ones over the pulses add one rounding each on either side, and
/// what matters is only how this moves two scores against each other.
#[cfg(target_arch = "aarch64")]
const MARGIN: f32 = 1.0 / (1 << 17) as f32;

/// The pulses of `x` in `iy[..x.len()]` (what follows, up to a block, is overwritten too) and `yy`.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn search(x: &[f32], iy: &mut [i32; 176], k: i32) -> Option<f32> {
    if !crate::arch::cpu::neon() {
        return None;
    }
    // SAFETY: NEON is baseline; each arm has `4 * B` of at least `x.len()`, less than 4 above it.
    unsafe {
        match x.len() {
            2..=4 => neon::search::<1>(x, iy, k),
            5..=8 => neon::search::<2>(x, iy, k),
            9..=12 => neon::search::<3>(x, iy, k),
            13..=16 => neon::search::<4>(x, iy, k),
            17..=20 => neon::search::<5>(x, iy, k),
            21..=MAX_N => neon::search::<6>(x, iy, k),
            _ => None,
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{MARGIN, MAX_N};
    use std::arch::aarch64::*;

    /// 0 for the lanes in use, then infinity: read from `MAX_N - n`.
    static PAD: [f32; 2 * MAX_N] = {
        let mut p = [0.0; 2 * MAX_N];
        let mut i = MAX_N;
        while i < 2 * MAX_N {
            p[i] = f32::INFINITY;
            i += 1;
        }
        p
    };

    /// Byte indices that move the last `r` lanes to the front and clear the rest: from `16 - 4 * r`.
    static TAIL: [u8; 32] = {
        let mut t = [255u8; 32];
        let mut i = 0;
        while i < 16 {
            t[i] = i as u8;
            i += 1;
        }
        t
    };

    /// `x` in `B` vectors, zeros after its end.
    #[inline(always)]
    unsafe fn load<const B: usize>(x: &[f32]) -> [float32x4_t; B] {
        let (n, p) = (x.len(), x.as_ptr());
        let mut v = [vdupq_n_f32(0.0); B];
        if n < 4 {
            let two = vld1_f32(p);
            v[0] = vcombine_f32(two, vdup_n_f32(0.0));
            if n == 3 {
                v[0] = vld1q_lane_f32::<2>(p.add(2), v[0]);
            }
            return v;
        }
        for (b, v) in v[..B - 1].iter_mut().enumerate() {
            *v = vld1q_f32(p.add(4 * b));
        }
        let rest = n - 4 * (B - 1);
        let last = vreinterpretq_u8_f32(vld1q_f32(p.add(n - 4)));
        v[B - 1] = vreinterpretq_f32_u8(vqtbl1q_u8(last, vld1q_u8(TAIL.as_ptr().add(16 - 4 * rest))));
        v
    }

    /// The bits set in any of the vectors.
    #[inline(always)]
    unsafe fn any<const B: usize>(v: [uint32x4_t; B]) -> uint32x4_t {
        let mut a = v[0];
        for v in &v[1..] {
            a = vorrq_u32(a, *v);
        }
        a
    }

    /// The one lane that is not 0, in all four.
    #[inline(always)]
    unsafe fn spread(v: uint32x4_t) -> float32x4_t {
        let v = vpmaxq_u32(v, v);
        vreinterpretq_f32_u32(vpmaxq_u32(v, v))
    }

    #[inline(always)]
    unsafe fn total<const B: usize>(v: [float32x4_t; B]) -> f32 {
        let mut a = v[0];
        for v in &v[1..] {
            a = vaddq_f32(a, *v);
        }
        vaddvq_f32(a)
    }

    /// # Safety
    /// `2 <= x.len()`, `4 * (B - 1) < x.len() <= 4 * B <= MAX_N`.
    #[inline(never)]
    pub(super) unsafe fn search<const B: usize>(x: &[f32], iy: &mut [i32; 176], k: i32) -> Option<f32> {
        let n = x.len();
        debug_assert!(n >= 2 && 4 * (B - 1) < n && n <= 4 * B && 4 * B <= MAX_N);
        let zero = vdupq_n_f32(0.0);
        let signed: [float32x4_t; B] = load(x);
        let xa = signed.map(|v| vabsq_f32(v));
        // twice the pulses at each position, infinite after the end
        let mut y: [float32x4_t; B] = std::array::from_fn(|b| vld1q_f32(PAD.as_ptr().add(MAX_N - n + 4 * b)));
        let (mut xy, mut yy) = (zero, zero);
        let mut left = k;
        if k > (n >> 1) as i32 {
            let sum = total(xa);
            if !(sum > 1e-14f32 && sum < 63.0f32) {
                return None;
            }
            let rcp = (k as f32 + 0.8f32) * (1.0f32 / sum);
            let mut close = [vdupq_n_u32(0); B];
            let (mut p, mut pp, mut xp) = ([zero; B], [zero; B], [zero; B]);
            for b in 0..B {
                let v = vmulq_n_f32(xa[b], rcp);
                p[b] = vrndmq_f32(v);
                // next to a whole number `rcp` as libopus has it may lead to the other side
                close[b] = vcgtq_f32(vmulq_n_f32(v, MARGIN), vabdq_f32(v, vrndnq_f32(v)));
                pp[b] = vmulq_f32(p[b], p[b]);
                xp[b] = vmulq_f32(p[b], xa[b]);
                y[b] = vaddq_f32(y[b], vaddq_f32(p[b], p[b]));
            }
            if vmaxvq_u32(any(close)) != 0 {
                return None;
            }
            left -= total(p) as i32;
            yy = vdupq_n_f32(total(pp));
            xy = vdupq_n_f32(total(xp));
            if left < 0 || left > n as i32 + 3 {
                return None;
            }
        } else if left > n as i32 + 3 {
            return None;
        }
        let (one, two) = (vdupq_n_f32(1.0), vreinterpretq_u32_f32(vdupq_n_f32(2.0)));
        let bits = |v: float32x4_t| vreinterpretq_u32_f32(v);
        // -1 for every score within the margin of the best, the best included
        let mut near = vdupq_n_u32(0);
        for _ in 0..left {
            yy = vaddq_f32(yy, one);
            let score: [float32x4_t; B] = std::array::from_fn(|b| {
                let s = vaddq_f32(xy, xa[b]);
                vdivq_f32(vmulq_f32(s, s), vaddq_f32(yy, y[b]))
            });
            let mut best = score[0];
            for s in &score[1..] {
                best = vmaxq_f32(best, *s);
            }
            let best = vpmaxq_f32(best, best);
            let best = vpmaxq_f32(best, best);
            let least = vmulq_n_f32(best, 1.0 - MARGIN);
            let hit: [uint32x4_t; B] = std::array::from_fn(|b| vceqq_f32(score[b], best));
            xy = vaddq_f32(xy, spread(any(std::array::from_fn::<_, B, _>(|b| vandq_u32(hit[b], bits(xa[b]))))));
            yy = vaddq_f32(yy, spread(any(std::array::from_fn::<_, B, _>(|b| vandq_u32(hit[b], bits(y[b]))))));
            for b in 0..B {
                y[b] = vaddq_f32(y[b], vreinterpretq_f32_u32(vandq_u32(hit[b], two)));
                near = vaddq_u32(near, vcgeq_f32(score[b], least));
            }
        }
        // the best counts itself every time (never after a NaN), so more or less is a near-tie
        if vaddvq_u32(near) as i32 != -left {
            return None;
        }
        for b in 0..B {
            let negative = vreinterpretq_s32_u32(vcltzq_f32(signed[b]));
            let pulses = vshrq_n_s32::<1>(vcvtq_s32_f32(y[b]));
            vst1q_s32(iy.as_mut_ptr().add(4 * b), vsubq_s32(veorq_s32(pulses, negative), negative));
        }
        Some(vgetq_lane_f32::<0>(yy))
    }
}
