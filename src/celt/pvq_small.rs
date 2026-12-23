//! `op_pvq_search_c` for the short vectors that make up most of a frame, all in registers.
//!
//! The search returns pulse counts and their energy, a whole number: its float sums only take part
//! in decisions (`arch/bound.rs`), the rounded first guess and which position gets the next pulse.
//! So the sums are taken in lanes, and a call where any decision was too close to be sure of what
//! libopus's serial code does returns `None` for the port to do. That is found out once at the end:
//! no branch depends on the data between the pulses. Exact and stock arm64 mode share this code (stock
//! x86 has a search of its own, `arch/stock_x86.rs`).

/// Longest vector taken.
pub(crate) const MAX_N: usize = 24;

/// Relative margin of a decision, twice what is needed.
///
/// `xy` is off by at most 6.1e-6 of itself: 2.9e-6 from the order of the sums of the first guess (24
/// terms on either side, 2^-24 each) and as much again from adding up to 27 pulses. That moves all
/// scores `(xy + x)^2 / (yy + y)` the same way, and two of them against each other by no more than
/// `2 * x / (xy + x)` of it, for the larger `x`. Once `xy` is not 0 it has the largest `x` in it, so
/// that factor is at most 1. With the roundings of the scores themselves: 7.1e-6. `yy` and `y` are
/// whole numbers, without error. The sum behind the first guess is closer than `xy`.
const MARGIN: f32 = 1.0 / (1 << 16) as f32;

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

/// The pulses of `x` in `iy[..x.len()]` (what follows, up to a block, is overwritten too) and `yy`.
#[inline]
pub(crate) fn search(x: &[f32], iy: &mut [i32; 176], k: i32) -> Option<f32> {
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        // SAFETY: NEON is baseline; each arm has `4 * B` of at least `x.len()`, less than 4 above it.
        return unsafe {
            match x.len() {
                2..=4 => neon::search::<1>(x, iy, k),
                5..=8 => neon::search::<2>(x, iy, k),
                9..=12 => neon::search::<3>(x, iy, k),
                13..=16 => neon::search::<4>(x, iy, k),
                17..=20 => neon::search::<5>(x, iy, k),
                21..=MAX_N => neon::search::<6>(x, iy, k),
                _ => None,
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() {
        // SAFETY: AVX2 detected; each arm has `8 * B` of at least `x.len()`, less than 8 above it.
        return unsafe {
            match x.len() {
                2..=8 => avx2::search::<1>(x, iy, k),
                9..=16 => avx2::search::<2>(x, iy, k),
                17..=MAX_N => avx2::search::<3>(x, iy, k),
                _ => None,
            }
        };
    }
    let _ = (x, iy, k);
    None
}

/// The search for one instruction set: `$w` lanes a vector, the operations in `$v`. Masks are
/// vectors with all or no bits set in a lane.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! kernel {
    ($features:literal, $w:literal, $v:ident) => {
        use super::{MARGIN, MAX_N, PAD};

        #[inline]
        #[target_feature(enable = $features)]
        fn fold<const B: usize>(v: [$v::V; B], f: impl Fn($v::V, $v::V) -> $v::V) -> $v::V {
            let mut a = v[0];
            for v in &v[1..] {
                a = f(a, *v);
            }
            a
        }

        /// # Safety
        /// The target features; `2 <= x.len()`, `$w * (B - 1) < x.len() <= $w * B <= MAX_N`.
        #[inline(never)]
        #[target_feature(enable = $features)]
        pub(super) unsafe fn search<const B: usize>(x: &[f32], iy: &mut [i32; 176], k: i32) -> Option<f32> {
            let n = x.len();
            debug_assert!(n >= 2 && $w * (B - 1) < n && n <= $w * B && $w * B <= MAX_N);
            let zero = $v::splat(0.0);
            let mut signed = [zero; B];
            for b in 0..B - 1 {
                signed[b] = $v::load(x.as_ptr().add($w * b));
            }
            signed[B - 1] = $v::load_end(x, n - $w * (B - 1));
            let xa = signed.map(|v| $v::abs(v));
            let sum = $v::sum(fold(xa, |a, b| $v::add(a, b)));
            if !(sum > 1e-14f32 && sum < 63.0f32) {
                return None; // NaN included
            }
            // twice the pulses at each position, infinite after the end
            let mut y = [zero; B];
            for (b, y) in y.iter_mut().enumerate() {
                *y = $v::load(PAD.as_ptr().add(MAX_N - n + $w * b));
            }
            let (mut xy, mut yy) = (zero, zero);
            let mut left = k;
            if k > (n >> 1) as i32 {
                let rcp = $v::splat((k as f32 + 0.8f32) * (1.0f32 / sum));
                let margin = $v::splat(MARGIN);
                let mut close = zero;
                let (mut p, mut pp, mut xp) = ([zero; B], [zero; B], [zero; B]);
                for b in 0..B {
                    let v = $v::mul(xa[b], rcp);
                    p[b] = $v::floor(v);
                    // next to a whole number `rcp` as libopus has it may lead to the other side
                    let off = $v::abs($v::sub(v, $v::round(v)));
                    close = $v::or(close, $v::gt($v::mul(v, margin), off));
                    pp[b] = $v::mul(p[b], p[b]);
                    xp[b] = $v::mul(p[b], xa[b]);
                    y[b] = $v::add(y[b], $v::add(p[b], p[b]));
                }
                if $v::count(close) != 0 {
                    return None;
                }
                left -= $v::sum(fold(p, |a, b| $v::add(a, b))) as i32;
                yy = $v::splat($v::sum(fold(pp, |a, b| $v::add(a, b))));
                xy = $v::splat($v::sum(fold(xp, |a, b| $v::add(a, b))));
            }
            if left < 0 || left > n as i32 + 3 {
                return None;
            }
            let (one, two, under) = ($v::splat(1.0), $v::splat(2.0), $v::splat(1.0 - MARGIN));
            // one for every score within the margin of the best, the best included
            let mut near = $v::none();
            for _ in 0..left {
                yy = $v::add(yy, one);
                let mut score = [zero; B];
                for b in 0..B {
                    let s = $v::add(xy, xa[b]);
                    score[b] = $v::div($v::mul(s, s), $v::add(yy, y[b]));
                }
                let best = $v::max_everywhere(fold(score, |a, b| $v::max(a, b)));
                let least = $v::mul(best, under);
                let (mut hit, mut hit_x, mut hit_y) = ([zero; B], [zero; B], [zero; B]);
                for b in 0..B {
                    hit[b] = $v::eq(score[b], best);
                    hit_x[b] = $v::and(hit[b], xa[b]);
                    hit_y[b] = $v::and(hit[b], y[b]);
                }
                xy = $v::add(xy, $v::one_everywhere(fold(hit_x, |a, b| $v::or(a, b))));
                yy = $v::add(yy, $v::one_everywhere(fold(hit_y, |a, b| $v::or(a, b))));
                for b in 0..B {
                    y[b] = $v::add(y[b], $v::and(hit[b], two));
                    near = $v::tally(near, $v::ge(score[b], least));
                }
            }
            // the best counts itself every time, so any more is a near-tie
            if $v::tallied(near) != left {
                return None;
            }
            for b in 0..B {
                $v::store_pulses(iy.as_mut_ptr().add($w * b), y[b], signed[b]);
            }
            Some($v::first(yy))
        }
    };
}

/// Safe one-instruction wrappers (or close to it), so that the search reads the same for both.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! ops {
    ($features:literal, $($name:ident($($arg:ident: $t:ty),*) -> $r:ty = $e:expr;)*) => {
        $(#[inline]
        #[target_feature(enable = $features)]
        pub(super) fn $name($($arg: $t),*) -> $r {
            $e
        })*
    };
}

#[cfg(target_arch = "aarch64")]
mod neon {
    mod v {
        use std::arch::aarch64::*;
        pub(super) type V = float32x4_t;
        type U = uint32x4_t;
        ops! { "neon",
            f(a: U) -> V = vreinterpretq_f32_u32(a);
            u(a: V) -> U = vreinterpretq_u32_f32(a);
            splat(a: f32) -> V = vdupq_n_f32(a);
            add(a: V, b: V) -> V = vaddq_f32(a, b);
            sub(a: V, b: V) -> V = vsubq_f32(a, b);
            mul(a: V, b: V) -> V = vmulq_f32(a, b);
            div(a: V, b: V) -> V = vdivq_f32(a, b);
            max(a: V, b: V) -> V = vmaxq_f32(a, b);
            abs(a: V) -> V = vabsq_f32(a);
            floor(a: V) -> V = vrndmq_f32(a);
            round(a: V) -> V = vrndnq_f32(a);
            and(a: V, b: V) -> V = f(vandq_u32(u(a), u(b)));
            or(a: V, b: V) -> V = f(vorrq_u32(u(a), u(b)));
            gt(a: V, b: V) -> V = f(vcgtq_f32(a, b));
            ge(a: V, b: V) -> V = f(vcgeq_f32(a, b));
            eq(a: V, b: V) -> V = f(vceqq_f32(a, b));
            sum(a: V) -> f32 = vaddvq_f32(a);
            first(a: V) -> f32 = vgetq_lane_f32::<0>(a);
            count(a: V) -> i32 = tallied(tally(none(), a));
            none() -> U = vdupq_n_u32(0);
            tally(n: U, mask: V) -> U = vsubq_u32(n, u(mask));
            tallied(n: U) -> i32 = vaddvq_u32(n) as i32;
        }

        /// The largest lane in all lanes.
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) fn max_everywhere(a: V) -> V {
            let a = vpmaxq_f32(a, a);
            vpmaxq_f32(a, a)
        }

        /// The one lane that is not 0 in all lanes.
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) fn one_everywhere(a: V) -> V {
            let a = vpmaxq_u32(u(a), u(a));
            f(vpmaxq_u32(a, a))
        }

        /// # Safety
        /// Four readable floats at `p`.
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) unsafe fn load(p: *const f32) -> V {
            vld1q_f32(p)
        }

        /// The last `n` floats of `x`, zeros after them.
        ///
        /// # Safety
        /// `1 <= n <= 4`, `n <= x.len()`; `n == x.len() >= 2` if that is less than 4.
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) unsafe fn load_end(x: &[f32], n: usize) -> V {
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
            let p = x.as_ptr();
            if x.len() >= 4 {
                let last = vreinterpretq_u8_f32(vld1q_f32(p.add(x.len() - 4)));
                return vreinterpretq_f32_u8(vqtbl1q_u8(last, vld1q_u8(TAIL.as_ptr().add(16 - 4 * n))));
            }
            let two = vcombine_f32(vld1_f32(p), vdup_n_f32(0.0));
            if n == 3 {
                vld1q_lane_f32::<2>(p.add(2), two)
            } else {
                two
            }
        }

        /// Half of `y`, with the sign of `x`, as integers.
        ///
        /// # Safety
        /// Room for four at `p`.
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) unsafe fn store_pulses(p: *mut i32, y: V, x: V) {
            let negative = vreinterpretq_s32_u32(vcltzq_f32(x));
            let pulses = vshrq_n_s32::<1>(vcvtq_s32_f32(y));
            vst1q_s32(p, vsubq_s32(veorq_s32(pulses, negative), negative));
        }
    }
    kernel!("neon", 4, v);
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    mod v {
        use std::arch::x86_64::*;
        pub(super) type V = __m256;
        type U = __m256i;
        ops! { "avx2",
            splat(a: f32) -> V = _mm256_set1_ps(a);
            add(a: V, b: V) -> V = _mm256_add_ps(a, b);
            sub(a: V, b: V) -> V = _mm256_sub_ps(a, b);
            mul(a: V, b: V) -> V = _mm256_mul_ps(a, b);
            div(a: V, b: V) -> V = _mm256_div_ps(a, b);
            max(a: V, b: V) -> V = _mm256_max_ps(a, b);
            abs(a: V) -> V = _mm256_andnot_ps(_mm256_set1_ps(-0.0), a);
            floor(a: V) -> V = _mm256_floor_ps(a);
            round(a: V) -> V = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a);
            and(a: V, b: V) -> V = _mm256_and_ps(a, b);
            or(a: V, b: V) -> V = _mm256_or_ps(a, b);
            gt(a: V, b: V) -> V = _mm256_cmp_ps::<_CMP_GT_OQ>(a, b);
            ge(a: V, b: V) -> V = _mm256_cmp_ps::<_CMP_GE_OQ>(a, b);
            eq(a: V, b: V) -> V = _mm256_cmp_ps::<_CMP_EQ_OQ>(a, b);
            first(a: V) -> f32 = _mm256_cvtss_f32(a);
            count(a: V) -> i32 = _mm256_movemask_ps(a).count_ones() as i32;
            none() -> U = _mm256_setzero_si256();
            tally(n: U, mask: V) -> U = _mm256_sub_epi32(n, _mm256_castps_si256(mask));
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn sum(a: V) -> f32 {
            let q = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let d = _mm_add_ps(q, _mm_movehl_ps(q, q));
            _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps::<1>(d, d)))
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn tallied(n: U) -> i32 {
            let q = _mm_add_epi32(_mm256_castsi256_si128(n), _mm256_extracti128_si256::<1>(n));
            let d = _mm_add_epi32(q, _mm_shuffle_epi32::<0b01_00_11_10>(q));
            _mm_cvtsi128_si32(_mm_add_epi32(d, _mm_shuffle_epi32::<1>(d)))
        }

        /// The largest lane in all lanes.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn max_everywhere(a: V) -> V {
            let q = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let d = _mm_max_ps(q, _mm_movehl_ps(q, q));
            _mm256_broadcastss_ps(_mm_max_ss(d, _mm_shuffle_ps::<1>(d, d)))
        }

        /// The one lane that is not 0 in all lanes.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn one_everywhere(a: V) -> V {
            let q = _mm_or_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let d = _mm_or_ps(q, _mm_movehl_ps(q, q));
            _mm256_broadcastss_ps(_mm_or_ps(d, _mm_shuffle_ps::<1>(d, d)))
        }

        /// # Safety
        /// Eight readable floats at `p`.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn load(p: *const f32) -> V {
            _mm256_loadu_ps(p)
        }

        /// The last `n` floats of `x`, zeros after them.
        ///
        /// # Safety
        /// `1 <= n <= 8`, `n <= x.len()`.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn load_end(x: &[f32], n: usize) -> V {
            // a masked load does not touch what it leaves out
            let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            _mm256_maskload_ps(x.as_ptr().add(x.len() - n), _mm256_cmpgt_epi32(_mm256_set1_epi32(n as i32), lanes))
        }

        /// Half of `y`, with the sign of `x`, as integers.
        ///
        /// # Safety
        /// Room for eight at `p`.
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn store_pulses(p: *mut i32, y: V, x: V) {
            let negative = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_setzero_ps()));
            let pulses = _mm256_srai_epi32::<1>(_mm256_cvtps_epi32(y));
            let signed = _mm256_sub_epi32(_mm256_xor_si256(pulses, negative), negative);
            _mm256_storeu_si256(p as *mut __m256i, signed);
        }
    }
    kernel!("avx2", 8, v);
}
