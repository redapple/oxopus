//! `tf_analysis`: the best Haar level of a band from bounds.
//!
//! libopus takes the L1 norm of the band and of each of its successive Haar steps, one element
//! after the other, weights them and keeps the smallest: only their order counts. A Haar step
//! turns `a, b` into `h (a + b), h (a - b)`, `h` = 1/sqrt(2), and `|a + b| + |a - b|` is
//! `2 max(|a|, |b|)`: the norm of each step comes from the step before. All pairs of the strides
//! 1, 2, 4 and 8 lie in blocks of 16 elements, so a block goes through all steps in registers,
//! without the factors `h`, which are applied to the sums.
//!
//! The bound, with `u = 2^-24` and `S` the norm of the band: a step makes a norm at most `sqrt(2)`
//! times larger, exact or an error, so the norm `S_k` of step `k`, and the errors it inherits, are
//! at most `2^(k/2)` times `S` and the errors made. A step of the port rounds twice, `2 u` of its
//! output, one here once; the serial sum of `n` elements costs `n u`, the one in lanes
//! `(n / 8 + 8) u`; the weights and factors a few more. In all less than
//! `(1.2 n + 32) u 2^(k/2) S`.

use crate::arch::bound;
use crate::arch::v4::V4;

/// The norms of the band, then of its Haar steps with strides 1, 2, 4 and 8, all but the first
/// unscaled; last, that of a step with stride `1 << lm` (2 or 3) on the band itself.
#[inline(always)]
fn norms(x: &[f32], lm: usize) -> [f32; 6] {
    let mut sums = [V4::splat(0.0); 6];
    let mut block = |x: &[f32; 16]| {
        let v: [V4; 4] = std::array::from_fn(|k| V4::load(x[4 * k..].first_chunk().unwrap()));
        let a = v.map(V4::abs);
        sums[0] = sums[0].add(a[0].add(a[1])).add(a[2].add(a[3]));
        let far = if lm == 3 { [a[0].max(a[2]), a[1].max(a[3])] } else { [a[0].max(a[1]), a[2].max(a[3])] };
        sums[5] = sums[5].add(far[0].add(far[1]));
        // Each step: its pairs side by side, the norm it will have, and the step itself. The
        // elements are 0 2 4 6, 8 10 12 14, 1 3 5 7, 9 11 13 15 after the first, then
        // 0 4 8 12, 2 6 10 14, 1 5 9 13, 3 7 11 15, then 0 8 2 10, ...
        let ([e0, o0], [e1, o1]) = (v[0].unzip(v[1]), v[2].unzip(v[3]));
        let mut pairs = [[e0, o0], [e1, o1]];
        for k in 1..4 {
            let m = pairs.map(|[a, b]| a.abs().max(b.abs()));
            sums[k] = sums[k].add(m[0].add(m[1]));
            let [[a, b], [c, d]] = pairs;
            pairs = [a.add(b).unzip(c.add(d)), a.sub(b).unzip(c.sub(d))];
        }
        let m = pairs.map(|[a, b]| a.abs().max(b.abs()));
        sums[4] = sums[4].add(m[0].add(m[1]));
    };
    let (blocks, rest) = x.as_chunks::<16>();
    for b in blocks {
        block(b);
    }
    if !rest.is_empty() {
        let mut b = [0.0f32; 16];
        b[..rest.len()].copy_from_slice(rest);
        block(&b);
    }
    let ([a, b], [c, d], [e, f]) = (sums[0].sums(sums[1]), sums[2].sums(sums[3]), sums[4].sums(sums[5]));
    [a, b, c, d, e, f]
}

/// `best_level` of one band `x`, `None` where the bounds do not decide.
#[inline]
pub(super) fn best_level(x: &[f32], lm: usize, is_transient: bool, bias: f32) -> Option<i32> {
    let narrow = x.len() == 1 << lm;
    let extra = is_transient && !narrow;
    if !bound::enabled_any_mode() || x.len() > 176 || lm > 3 || (extra && lm < 2) {
        return None;
    }
    let steps = lm + !(is_transient || narrow) as usize;
    let s = norms(x, lm);
    if s[0] == 0.0 {
        return Some(0); // all norms are zero
    }
    // NaN fails
    if !(s[0] > 1e-15 && s[0] < 1e15) {
        return None;
    }
    const H: f32 = 0.70710678f32;
    /// `2 h^k`, and `2^(k/2)` for the bound.
    const SCALE: [(f32, f32); 5] =
        [(1.0, 1.0), (2.0 * H, 1.4143), (2.0 * H * H, 2.0), (2.0 * H * H * H, 2.8285), (2.0 * H * H * H * H, 4.0)];
    // the weights are 1 - 0.01 * 4 to 1 + 0.02 * 4
    let err = 1.1f32 * (1.2f32 * x.len() as f32 + 32.0) * (f32::EPSILON / 2.0) * s[0];
    let weigh = |sum: f32, b: usize| sum + b as f32 * bias * sum;
    let mut best = (weigh(s[0], if is_transient { lm } else { 0 }), err);
    let mut level = 0;
    let mut undecided = false;
    let mut try_level = |l1: f32, err: f32, l: i32| match bound::greater(best.0, l1, best.1 + err) {
        Some(true) => {
            best = (l1, err);
            level = l;
        }
        Some(false) => {}
        None => undecided = true,
    };
    if extra {
        try_level(weigh(SCALE[1].0 * s[5], lm + 1), SCALE[1].1 * err, -1);
    }
    for k in 1..=steps {
        let b = if is_transient { lm - k } else { k };
        try_level(weigh(SCALE[k].0 * s[k], b), SCALE[k].1 * err, k as i32);
    }
    (!undecided).then_some(level)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celt::band_decisions::best_level_port;

    #[test]
    fn levels_match_the_port() {
        if !bound::enabled_any_mode() {
            return;
        }
        let mut seed = 5u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let (mut runs, mut decided) = (0, 0);
        let mut levels = [0usize; 6];
        for trial in 0..60_000usize {
            let lm = trial % 4;
            let n = [1usize, 2, 4, 6, 8, 12, 18, 22][trial / 4 % 8] << lm;
            let transient = trial / 32 % 2 == 1;
            let tf = [0.0f32, 0.2, 0.5, 0.99][trial / 64 % 4];
            let bias = 0.04f32 * (0.5f32 - tf).max(-0.25);
            let period = 1 << (trial / 256 % 5);
            let x: Vec<f32> = (0..n)
                .map(|j| match trial / 1280 % 5 {
                    0 => rnd(),
                    1 => rnd() * rnd() * rnd() * rnd(),
                    2 => (j % period == 0) as u8 as f32 + 0.05 * rnd(),
                    3 => if j / period % 2 == 0 { 0.3 + 0.1 * rnd() } else { 0.01 * rnd() },
                    _ => if trial % 3 == 0 { 0.0 } else { 0.25 },
                })
                .collect();
            for fma in [false, true] {
                let port = best_level_port(&x, lm, transient, bias, fma);
                levels[(port + 1) as usize] += 1;
                let bounds = best_level(&x, lm, transient, bias);
                if lm == 3 && trial / 1280 % 5 != 4 {
                    runs += 1;
                    decided += bounds.is_some() as usize;
                }
                assert!(bounds.is_none_or(|b| b == port), "trial {trial} n {n} lm {lm}: {bounds:?} {port}");
            }
        }
        println!("{decided} of {runs}, levels {levels:?}");
        assert!(decided * 100 > runs * 98 && levels.iter().all(|&l| l > 500), "{decided} of {runs}, {levels:?}");
    }
}
