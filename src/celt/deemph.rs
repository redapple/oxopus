//! De-emphasis of one frame in eight segments at once, exact.
//!
//! `y[i] = x[i] + 1e-30 + m; m = coef * y[i]` is a serial chain of one add and one multiply
//! per sample. Cut into segments, each filter but the first of a channel starts [`WARMUP`]
//! samples early from a guess (`mem`): a wrong memory fades by `coef` per sample, so it has
//! normally reached the exact bits when its segment starts. Every segment is then checked in
//! order against the end memory of the one before it, and computed again serially if the two
//! differ in any bit (a signal dropping to silence does that). The output is therefore that of
//! the serial loop. The technique is the one opus1 (BSD-3-Clause) uses.
//!
//! SSE2 and NEON are the baseline of their targets; both run the same lane code.

/// Run-in of the segments that do not know their starting memory.
const WARMUP: usize = 160;
/// Shorter frames are left to the serial loop.
pub(crate) const MIN_N: usize = 480;
const SCALE: f32 = 1.0 / 32768.0;
const TINY: f32 = 1e-30;

#[cfg(target_arch = "aarch64")]
mod v {
    use std::arch::aarch64::*;
    pub(super) type V = float32x4_t;
    #[inline(always)]
    pub(super) unsafe fn load(p: *const f32) -> V {
        vld1q_f32(p)
    }
    #[inline(always)]
    pub(super) unsafe fn store(p: *mut f32, v: V) {
        vst1q_f32(p, v)
    }
    #[inline(always)]
    pub(super) unsafe fn splat(x: f32) -> V {
        vdupq_n_f32(x)
    }
    #[inline(always)]
    pub(super) unsafe fn add(a: V, b: V) -> V {
        vaddq_f32(a, b)
    }
    #[inline(always)]
    pub(super) unsafe fn mul(a: V, b: V) -> V {
        vmulq_f32(a, b)
    }
    #[inline(always)]
    pub(super) unsafe fn zip(a: V, b: V) -> (V, V) {
        (vzip1q_f32(a, b), vzip2q_f32(a, b))
    }
    #[inline(always)]
    pub(super) unsafe fn transpose(r: [V; 4]) -> [V; 4] {
        let t0 = vreinterpretq_f64_f32(vtrn1q_f32(r[0], r[1]));
        let t1 = vreinterpretq_f64_f32(vtrn2q_f32(r[0], r[1]));
        let t2 = vreinterpretq_f64_f32(vtrn1q_f32(r[2], r[3]));
        let t3 = vreinterpretq_f64_f32(vtrn2q_f32(r[2], r[3]));
        [
            vreinterpretq_f32_f64(vtrn1q_f64(t0, t2)),
            vreinterpretq_f32_f64(vtrn1q_f64(t1, t3)),
            vreinterpretq_f32_f64(vtrn2q_f64(t0, t2)),
            vreinterpretq_f32_f64(vtrn2q_f64(t1, t3)),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
mod v {
    use std::arch::x86_64::*;
    pub(super) type V = __m128;
    #[inline(always)]
    pub(super) unsafe fn load(p: *const f32) -> V {
        _mm_loadu_ps(p)
    }
    #[inline(always)]
    pub(super) unsafe fn store(p: *mut f32, v: V) {
        _mm_storeu_ps(p, v)
    }
    #[inline(always)]
    pub(super) unsafe fn splat(x: f32) -> V {
        _mm_set1_ps(x)
    }
    #[inline(always)]
    pub(super) unsafe fn add(a: V, b: V) -> V {
        _mm_add_ps(a, b)
    }
    #[inline(always)]
    pub(super) unsafe fn mul(a: V, b: V) -> V {
        _mm_mul_ps(a, b)
    }
    #[inline(always)]
    pub(super) unsafe fn zip(a: V, b: V) -> (V, V) {
        (_mm_unpacklo_ps(a, b), _mm_unpackhi_ps(a, b))
    }
    #[inline(always)]
    pub(super) unsafe fn transpose(r: [V; 4]) -> [V; 4] {
        let t0 = _mm_unpacklo_ps(r[0], r[1]);
        let t1 = _mm_unpackhi_ps(r[0], r[1]);
        let t2 = _mm_unpacklo_ps(r[2], r[3]);
        let t3 = _mm_unpackhi_ps(r[2], r[3]);
        [_mm_movelh_ps(t0, t2), _mm_movehl_ps(t2, t0), _mm_movelh_ps(t1, t3), _mm_movehl_ps(t3, t1)]
    }
}

/// Filters the frame `x[c][at..]` into interleaved stereo `pcm` (`n = pcm.len() / 2`, a
/// multiple of 32, at least [`MIN_N`]) and returns the new memories. `x[c]` needs `WARMUP`
/// samples before `at` (any values). With `mono` only `x[0]` and `mem[0]` are used and each
/// output goes to both channels.
pub(crate) fn deemph(x: [&[f32]; 2], at: usize, pcm: &mut [f32], coef: f32, mem: [f32; 2], mono: bool) -> [f32; 2] {
    if mono {
        segments::<true, false>(x, at, pcm, coef, mem)
    } else {
        segments::<false, false>(x, at, pcm, coef, mem)
    }
}

/// [`deemph`] for the accumulate path of `deemphasis()` (hybrid frames): adds the output to `pcm`
/// and sums `x + m + 1e-30` instead of `x + 1e-30 + m`, as the C code does there. The filters write
/// a scratch frame first, so a segment that has to be recomputed has not touched `pcm` yet.
pub(crate) fn deemph_accum(
    x: [&[f32]; 2],
    at: usize,
    pcm: &mut [f32],
    coef: f32,
    mem: [f32; 2],
    mono: bool,
) -> [f32; 2] {
    let mut tmp = [0f32; 2 * 960];
    let tmp = &mut tmp[..pcm.len()];
    let mem = if mono {
        segments::<true, true>(x, at, tmp, coef, mem)
    } else {
        segments::<false, true>(x, at, tmp, coef, mem)
    };
    for (p, t) in pcm.iter_mut().zip(tmp.iter()) {
        *p += *t;
    }
    mem
}

/// Eight filters: `MONO`, eight segments of channel 0; otherwise four of each channel.
/// Returns the memories of the two output channels.
/// `MEM_FIRST`: the memory is added before the 1e-30 (accumulate path).
fn segments<const MONO: bool, const MEM_FIRST: bool>(
    x: [&[f32]; 2],
    at: usize,
    pcm: &mut [f32],
    coef: f32,
    mem: [f32; 2],
) -> [f32; 2] {
    let n = pcm.len() / 2;
    let per_ch = if MONO { 8 } else { 4 };
    let seg = n / per_ch;
    assert!(n >= MIN_N && n.is_multiple_of(32) && at >= WARMUP && pcm.len() == 2 * n);
    assert!(x[0].len() >= at + n && (MONO || x[1].len() >= at + n));
    let chan = |s: usize| if MONO { 0 } else { s / 4 };
    // Where each filter's run-in starts.
    // SAFETY: `at - WARMUP + (per_ch - 1) * seg` is below `at + n <= x[c].len()`.
    let xp: [*const f32; 8] = std::array::from_fn(|s| unsafe { x[chan(s)].as_ptr().add(at - WARMUP + (s % per_ch) * seg) });
    let out = pcm.as_mut_ptr();
    let mut start = [0f32; 8];
    let mut end = [0f32; 8];
    // SAFETY: filter `s` reads `xp[s][t..t + 4]` for `t < WARMUP + seg`, so below
    // `at + (s % per_ch + 1) * seg <= at + n`. It writes its samples `k..k + 4`, `k < seg`, of
    // segment `q = s % per_ch`: indices `2 * (q * seg + k)..` plus 8, below `2 * n`. `seg` and
    // `WARMUP` are multiples of 4.
    unsafe {
        let tiny = v::splat(TINY);
        let c = v::splat(coef);
        let scale = v::splat(SCALE);
        // Four samples of each filter: per group of four filters, one vector per sample.
        let load = |t: usize| -> [[v::V; 4]; 2] {
            std::array::from_fn(|g| v::transpose(std::array::from_fn(|j| v::load(xp[4 * g + j].add(t)))))
        };
        // Four steps of all eight filters; returns the scaled outputs.
        let filter = |m: &mut [v::V; 2], x: [[v::V; 4]; 2]| -> [[v::V; 4]; 2] {
            let mut y = [[tiny; 4]; 2];
            for s in 0..4 {
                for g in 0..2 {
                    let t = if MEM_FIRST {
                        v::add(v::add(x[g][s], m[g]), tiny)
                    } else {
                        v::add(v::add(x[g][s], tiny), m[g])
                    };
                    m[g] = v::mul(t, c);
                    y[g][s] = v::mul(t, scale);
                }
            }
            y
        };
        let mut m = [v::splat(mem[0]), v::splat(mem[if MONO { 0 } else { 1 }])];
        let mut t = 0;
        while t < WARMUP {
            filter(&mut m, load(t));
            t += 4;
        }
        v::store(start.as_mut_ptr(), m[0]);
        v::store(start.as_mut_ptr().add(4), m[1]);
        // The first segment of each channel continues the frame before: exact.
        start[0] = mem[0];
        if !MONO {
            start[4] = mem[1];
        }
        m = [v::load(start.as_ptr()), v::load(start.as_ptr().add(4))];
        let mut k = 0;
        while k < seg {
            let y = filter(&mut m, load(WARMUP + k));
            // Back to one vector of four consecutive samples per filter.
            let rows = [v::transpose(y[0]), v::transpose(y[1])];
            for q in 0..4 {
                if MONO {
                    for (g, r) in rows.iter().enumerate() {
                        let p = out.add(2 * ((4 * g + q) * seg + k));
                        let (lo, hi) = v::zip(r[q], r[q]);
                        v::store(p, lo);
                        v::store(p.add(4), hi);
                    }
                } else {
                    let p = out.add(2 * (q * seg + k));
                    let (lo, hi) = v::zip(rows[0][q], rows[1][q]);
                    v::store(p, lo);
                    v::store(p.add(4), hi);
                }
            }
            k += 4;
        }
        v::store(end.as_mut_ptr(), m[0]);
        v::store(end.as_mut_ptr().add(4), m[1]);
    }
    // Check the guesses in order; `end[s - 1]` is exact once filter `s - 1` has passed.
    for s in 1..8 {
        if !MONO && s == 4 {
            continue;
        }
        if start[s].to_bits() != end[s - 1].to_bits() {
            let c = chan(s);
            let first = (s % per_ch) * seg;
            let mut m = end[s - 1];
            for i in first..first + seg {
                let y = if MEM_FIRST { x[c][at + i] + m + TINY } else { x[c][at + i] + TINY + m };
                m = coef * y;
                pcm[2 * i + c] = SCALE * y;
                if MONO {
                    pcm[2 * i + 1] = SCALE * y;
                }
            }
            end[s] = m;
        }
    }
    [end[if MONO { 7 } else { 3 }], end[7]]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the serial loop, on signals where the guess converges and where it cannot
    /// (silence, a drop in level, values near the smallest `f32`).
    #[test]
    fn matches_serial() {
        let mut seed = 7u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for n in [480usize, 960] {
            for kind in 0..6 {
                let at = 2048 - n;
                let x: [Vec<f32>; 2] = std::array::from_fn(|_| {
                    let mut x: Vec<f32> = (0..2048).map(|_| rnd() * 2e4).collect();
                    let cut = at + (rnd().abs() * n as f32) as usize;
                    match kind {
                        1 => x.fill(0.0),
                        2 => x[cut..].fill(0.0),
                        3 => x[cut..].iter_mut().for_each(|v| *v *= 3e-5),
                        4 => x.iter_mut().for_each(|v| *v *= 1e-36),
                        5 => x.fill(12345.0),
                        _ => {}
                    }
                    x
                });
                for mono in [false, true] {
                    let mem = [1234.5f32, if mono { 1234.5 } else { -3e-20 }];
                    let mut got = vec![7.0f32; 2 * n];
                    let gm = deemph([&x[0], &x[1]], at, &mut got, 0.850_000_6, mem, mono);
                    for c in 0..2 {
                        let src = &x[if mono { 0 } else { c }];
                        let mut m = mem[c];
                        for i in 0..n {
                            let y = src[at + i] + TINY + m;
                            m = 0.850_000_6 * y;
                            assert_eq!(got[2 * i + c].to_bits(), (SCALE * y).to_bits(), "n {n} kind {kind} ch {c} i {i}");
                        }
                        assert_eq!(gm[c].to_bits(), m.to_bits(), "memory: n {n} kind {kind} ch {c}");
                    }
                    let base: Vec<f32> = (0..2 * n).map(|i| (i as f32).sin()).collect();
                    let mut got = base.clone();
                    let gm = deemph_accum([&x[0], &x[1]], at, &mut got, 0.850_000_6, mem, mono);
                    for c in 0..2 {
                        let src = &x[if mono { 0 } else { c }];
                        let mut m = mem[c];
                        for i in 0..n {
                            let y = src[at + i] + m + TINY;
                            m = 0.850_000_6 * y;
                            let want = base[2 * i + c] + SCALE * y;
                            assert_eq!(got[2 * i + c].to_bits(), want.to_bits(), "accum n {n} kind {kind} ch {c} i {i}");
                        }
                        assert_eq!(gm[c].to_bits(), m.to_bits(), "accum memory: n {n} kind {kind} ch {c}");
                    }
                }
            }
        }
    }
}
