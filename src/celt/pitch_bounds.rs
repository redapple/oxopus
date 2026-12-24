//! The pitch estimate of the prefilter, from sums in lanes.
//!
//! What `pitch_search` and `remove_doubling` (`celt/pitch.rs`) hand on is a lag and a gain that
//! is only compared and quantised. Every sum behind them is therefore part of a decision
//! (`arch/bound.rs`): this module takes the sums in whatever order is fast, carries along how far
//! libopus's own can be from them, and answers only if that cannot change the outcome; otherwise
//! the port does. The bounds hold for any order of summation, fused or not, so
//! exact and stock mode share this code.

use crate::arch::bound;
use crate::arch::mathops::max32;
use crate::arch::scratch::Buf;
use crate::celt::pitch::{doubling_candidates, doubling_threshold, pitch_search_coarse, pitch_search_fine, scan};

/// A value of libopus known to lie in `lo..=hi`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Range {
    pub lo: f32,
    pub hi: f32,
}

/// Slack for the few roundings of an expression on either side.
const ROUND: f32 = 1e-6;

/// How far a sum of `n` products in lanes can be from the same sum in libopus, where at most
/// `chain` of them go through one accumulator, relative to the product of the norms: one rounding
/// a term on either side, and room for adding up the lanes.
fn rel(n: usize, chain: usize) -> f32 {
    (chain + n / 4 + 40) as f32 * 6.3e-8
}

/// Energies of the windows of a buffer. `at` is off by at most `err` from what a recurrence of
/// libopus holds for the window: it sums up to 480 squares, then adds and drops one per step for
/// up to 512 steps (1514 roundings at most, each of at most `total`), and the difference of two
/// prefix sums adds 504; 2^-24 each makes 1.21e-4. Most of that is the same for windows close to
/// each other: `near` is what is left for two of them at most 12 apart. The recurrence takes 12
/// steps from one to the other (48 roundings), the prefix sums at either end 4 blocks (24 each).
struct Energies {
    p: Buf,
    err: f32,
    near: f32,
}

impl Energies {
    /// `None` when the scale is out of the range where relative errors mean something.
    fn new(x: &[f32]) -> Option<Self> {
        debug_assert!(x.len() <= 992);
        let mut p = Buf::new(x.len() + 1);
        bound::prefix_energies(x, &mut p);
        let total = p[x.len()];
        (total > 1e-3 && total < 1e15).then_some(Energies { p, err: 1.5e-4 * (total + 1.0), near: 8e-6 * (total + 1.0) })
    }

    fn at(&self, start: usize, len: usize) -> f32 {
        self.p[start + len] - self.p[start]
    }
}

/// `num / sqrt(den)` for ranges.
fn over_sqrt(num: Range, den: Range) -> Range {
    let (small, large) = (den.lo.sqrt(), den.hi.sqrt());
    let lo = num.lo / if num.lo < 0.0 { small } else { large };
    let hi = num.hi / if num.hi < 0.0 { large } else { small };
    Range { lo: lo - ROUND * lo.abs(), hi: hi + ROUND * hi.abs() }
}

/// The parabola test at the end of both searches: +1, -1 or 0 from the correlations at three
/// neighbouring lags, each off by at most `err`.
fn offset(a: f32, b: f32, c: f32, err: f32) -> Option<i32> {
    // `c - a > 0.7 (b - a)`, the coefficients of the difference adding up to 2
    let err = 2.0f32 * err + ROUND * (a.abs() + b.abs() + c.abs());
    if bound::greater(c - a, 0.7f32 * (b - a), err)? {
        Some(1)
    } else if bound::greater(a - c, 0.7f32 * (b - c), err)? {
        Some(-1)
    } else {
        Some(0)
    }
}

/// The downsampled buffer of one frame: `half` lags of history, then the frame.
pub(crate) struct PitchBounds<'a> {
    buf: &'a [f32],
    half: usize,
    len: usize,
    energies: Energies,
    /// [`rel`] for the correlations of the frame, but those of the coarse search.
    rel: f32,
}

impl<'a> PitchBounds<'a> {
    pub(crate) fn new(buf: &'a [f32], half: usize) -> Option<Self> {
        let len = buf.len() - half;
        if !bound::enabled_any_mode() || len > 480 || half != 512 || !len.is_multiple_of(4) {
            return None;
        }
        // the inner products of stock libopus have four lanes
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let stock = crate::arch::stock::reassociated();
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let stock = false;
        let rel = rel(len, if stock { len / 4 } else { len });
        Some(PitchBounds { buf, half, len, energies: Energies::new(buf)?, rel })
    }

    fn frame(&self) -> &'a [f32] {
        &self.buf[self.half..]
    }

    /// The score `xcorr / sqrt(syy)` that lags have to stay below to lose against one with this
    /// `xcorr` and `syy` for certain, for [`loses`]. `norm_err` is `rel * |x|`, what the error of
    /// a correlation comes to in a score.
    fn bar(xcorr: f32, syy: f32, syy_err: f32, norm_err: f32) -> Option<f32> {
        let score = (1.0 - 4.0 * ROUND) * (xcorr / (syy + syy_err).sqrt() - norm_err);
        // 1.3 > sqrt(5 / 3), the most `sqrt((syy + err) / (syy - err))` can be in `loses`
        let bar = score - 1.3f32 * norm_err;
        // not so small that the squares in `find_best_pitch` could underflow
        (score > 1e-2 && bar > 0.0 && syy >= 4.0 * syy_err).then_some(bar)
    }

    #[inline(always)]
    fn loses(xcorr: f32, syy: f32, syy_err: f32, bar2: f32) -> bool {
        (syy >= 4.0 * syy_err) & ((xcorr <= 0.0) | (xcorr * xcorr < bar2 * (syy - syy_err)))
    }

    /// The two best lags of the coarse search, in either order.
    fn coarse_lags(&self, max_pitch: usize) -> Option<[usize; 2]> {
        let mut even = Buf::new(self.buf.len() / 2);
        for (o, v) in even.iter_mut().zip(self.buf.as_chunks::<2>().0) {
            *o = v[0];
        }
        let (at, len) = (self.half / 2, self.len / 2);
        let e = Energies::new(&even)?;
        let (mut xcorr, mut syy) = (Buf::new(max_pitch), Buf::new(max_pitch));
        bound::xcorr(&even[at..], &even, &mut xcorr);
        for (s, (a, b)) in syy.iter_mut().zip(e.p.iter().zip(&e.p[len..])) {
            *s = 1.0 + (b - a);
        }
        let [a, b] = scan(&xcorr, &syy);
        let norm_err = rel(len, len) * (e.at(at, len) + e.err).sqrt();
        let bar = |l: usize| Self::bar(xcorr[l], syy[l], e.err, norm_err);
        let bar = bar(a)?.min(bar(b)?);
        let mut left = 0u32;
        for (&x, &s) in xcorr.iter().zip(syy.iter()) {
            left += !Self::loses(x, s, e.err, bar * bar) as u32;
        }
        (a != b && left == 2).then_some([a, b])
    }

    /// `pitch_search` over `max_pitch` lags, with the port for the part that is too close to call.
    pub(crate) fn search(&self, max_pitch: usize) -> i32 {
        let (x, len) = (self.frame(), 2 * self.len);
        let best = self.coarse(max_pitch).unwrap_or_else(|| pitch_search_coarse(x, self.buf, len, max_pitch));
        self.fine(max_pitch, best).unwrap_or_else(|| pitch_search_fine(x, self.buf, len, max_pitch, best))
    }

    fn coarse(&self, max_pitch: usize) -> Option<[usize; 2]> {
        (max_pitch / 4 >= 64).then(|| self.coarse_lags(max_pitch / 4))?
    }

    fn fine(&self, max_pitch: usize, [a, b]: [usize; 2]) -> Option<i32> {
        // the lags within 2 of twice the best two, in order
        let lags = max_pitch / 2;
        let (a, b) = (2 * a.min(b), 2 * a.max(b));
        let mut at = [0usize; 10];
        let mut n = 0;
        for l in (a.saturating_sub(2)..=a + 2).chain((b - 2).max(a + 3)..=b + 2) {
            if l < lags {
                at[n] = l;
                n += 1;
            }
        }
        let at = &at[..n];
        let (mut xcorr, mut syy) = ([0.0f32; 10], [0.0f32; 10]);
        bound::dots(self.frame(), self.buf, at, &mut xcorr[..n]);
        let mut best = 0;
        for k in 0..n {
            xcorr[k] = max32(-1.0, xcorr[k]);
            syy[k] = 1.0 + self.energies.at(at[k], self.len);
            if xcorr[k] > 0.0 && (xcorr[best] <= 0.0 || xcorr[k] * xcorr[k] * syy[best] > xcorr[best] * xcorr[best] * syy[k]) {
                best = k;
            }
        }
        let (err, near) = (self.energies.err, self.energies.near);
        let norm_err = self.rel * (self.energies.at(self.half, self.len) + err).sqrt();
        let xcorr_err = |k: usize| norm_err * (syy[k] + err).sqrt();
        let low = xcorr[best] - xcorr_err(best);
        // not so small that the squares in `find_best_pitch` could underflow
        if !(low > 1e-2 * syy[best].sqrt() && syy[best] > 4.0 * err) {
            return None;
        }
        if xcorr[..n].iter().any(|x| x.is_nan()) {
            return None;
        }
        for k in 0..n {
            // 0 when no positive correlation is possible: such a lag never counts
            let high = max32(0.0, xcorr[k] + xcorr_err(k));
            // `high^2 / syy[k] < low^2 / syy[best]`, both energies off by the same `d` and a
            // little: linear in `d`, so its ends will do
            let (own, common) = if at[k].abs_diff(at[best]) <= 12 { (near, err) } else { (err, 0.0) };
            let below = |d: f32| {
                high * high * (syy[best] + d + own) < (1.0 - 4.0 * ROUND) * low * low * (syy[k] + d - own)
            };
            if k != best && !(high == 0.0 || (below(common) && below(-common))) {
                return None;
            }
        }
        let lag = at[best];
        let mut off = 0;
        if lag > 0 && lag < lags - 1 {
            // libopus leaves the lags it skips at 0
            let get = |k: usize, l: usize| if k < n && at[k] == l { (xcorr[k], syy[k]) } else { (0.0, 0.0) };
            let ((a, sa), (c, sc)) = (get(best.wrapping_sub(1), lag - 1), get(best + 1, lag + 1));
            let most = max32(syy[best], max32(sa, sc)) + err;
            off = offset(a, xcorr[best], c, norm_err * most.sqrt())?;
        }
        Some(2 * lag as i32 - off)
    }

    /// `remove_doubling`: the lag (out of `t0`) and the gain.
    pub(crate) fn remove_doubling(
        &self,
        minperiod0: i32,
        t0: i32,
        prev_period: i32,
        prev_gain: f32,
    ) -> Option<(i32, Range)> {
        let fma = crate::arch::stock_x86::arm_fma();
        let maxperiod = self.half as i32;
        let minperiod = minperiod0 / 2;
        let t0 = (t0 / 2).min(maxperiod - 1);
        let prev_period = prev_period / 2;
        let (cands, ncand) = doubling_candidates(t0, minperiod, maxperiod);
        let cands = &cands[..ncand];

        // correlations with the windows at `t0`, then both of each candidate
        let mut at = [0usize; 29];
        at[0] = self.half - t0 as usize;
        for (at, &(_, t1, t1b)) in at[1..].as_chunks_mut::<2>().0.iter_mut().zip(cands) {
            *at = [self.half - t1 as usize, self.half - t1b as usize];
        }
        let mut dots = [0.0f32; 29];
        bound::dots(self.frame(), self.buf, &at[..1 + 2 * ncand], &mut dots[..1 + 2 * ncand]);

        let rel = self.rel;
        let err = self.energies.err;
        let around = |e: f32| Range { lo: max32(0.0, e - err), hi: e + err };
        let xx = around(self.energies.at(self.half, self.len));
        // `xy`, `yy` and the gain of a window, or of the mean of two: `|x| |y|` bounds the error of
        // `xy`, for the mean as well (the square root is concave), and `1 + xx yy` bounds that
        let window = |xy: f32, yy: f32| {
            let yy = around(yy);
            let den = Range { lo: 1.0 + xx.lo * yy.lo, hi: 1.0 + xx.hi * yy.hi };
            let e = rel * den.hi.sqrt();
            let xy = Range { lo: xy - e, hi: xy + e };
            (xy, yy, over_sqrt(xy, den))
        };
        let (mut xy, mut yy, mut g) = window(dots[0], self.energies.at(at[0], self.len));
        let g0 = g;
        let mut t = t0;
        for (c, &(k, t1, _)) in cands.iter().enumerate().rev() {
            let (a, b) = (1 + 2 * c, 2 + 2 * c);
            let mean = |a: f32, b: f32| 0.5f32 * (a + b);
            let w = window(mean(dots[a], dots[b]), mean(self.energies.at(at[a], self.len), self.energies.at(at[b], self.len)));
            // rounding is monotonic, so the threshold of any `g0` in the range is in this one
            let thresh = |g0| doubling_threshold(k, t1, t0, g0, minperiod, prev_period, prev_gain, fma);
            if w.2.lo > thresh(g0.hi) {
                (xy, yy, g) = w;
                t = t1;
                break; // the last to pass counts
            } else if w.2.hi > thresh(g0.lo) || w.2.hi.is_nan() {
                return None;
            }
        }
        let gain = |xy: f32, yy: f32, g: f32| {
            let xy = max32(0.0, xy);
            let pg = if yy <= xy { 1.0f32 } else { xy / (yy + 1.0f32) };
            if pg > g {
                g
            } else {
                pg
            }
        };
        let gain = Range { lo: gain(xy.lo, yy.hi, g.lo), hi: gain(xy.hi, yy.lo, g.hi) };
        let gain = Range { lo: gain.lo - ROUND * gain.lo.abs(), hi: gain.hi + ROUND * gain.hi.abs() };

        let mid = self.half - t as usize;
        let at = [mid + 1, mid, mid - 1];
        let mut xcorr = [0.0f32; 3];
        bound::dots(self.frame(), self.buf, &at, &mut xcorr);
        // the three windows lie in one of `len + 2` samples
        let most = self.energies.at(mid - 1, self.len + 2) + err;
        let off = offset(xcorr[0], xcorr[1], xcorr[2], rel * (xx.hi * most).sqrt())?;
        Some(((2 * t + off).max(minperiod0), gain))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celt::pitch;

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 23) as f32 - 1.0
    }

    /// Every answer against the port, on periodic signals from clean to noisy, with silence, steps
    /// in level, NaN and huge values; returns how many of the searches and gains were decided.
    fn compare(n: usize, trials: usize) -> (usize, usize) {
        let (maxp, minp) = (1024usize, 15i32);
        let mut seed = 77u32;
        let (mut searches, mut gains) = (0, 0);
        for trial in 0..trials {
            let period = 20 + trial % 300;
            let noise = [0.0f32, 1e-7, 1e-5, 1e-3, 0.1, 10.0][trial % 6];
            let amp = [1.0f32, 3e4, 1e-3, 300.0][trial / 6 % 4];
            let mut shape: Vec<f32> = (0..period).map(|_| lcg(&mut seed)).collect();
            if trial % 5 == 0 {
                shape.fill(0.25);
            }
            if trial % 3 == 0 {
                // smooth: neighbouring lags score nearly the same
                shape = (0..period).map(|i| (i as f32 * std::f32::consts::TAU / period as f32).sin()).collect();
            }
            let mut buf: Vec<f32> =
                (0..(n + maxp) / 2).map(|i| amp * (shape[i % period] + noise * lcg(&mut seed))).collect();
            let frame = buf.len() - 100;
            match trial % 25 {
                7 => buf[..400].fill(0.0),
                8 => buf[frame..].fill(0.0),
                9 => buf.fill(0.0),
                10 => buf[300] = f32::NAN,
                11 => buf[frame] = 1e25,
                12 => buf[..400].iter_mut().for_each(|v| *v *= 1e-4),
                _ => {}
            }
            let Some(bounds) = PitchBounds::new(&buf, maxp / 2) else { continue };
            let lags = maxp - 3 * minp as usize;
            let lag = pitch::pitch_search(&buf[maxp / 2..], &buf, n, lags);
            assert_eq!(bounds.search(lags), lag, "search, n {n} trial {trial}");
            searches += bounds.coarse(lags).and_then(|b| bounds.fine(lags, b)).is_some() as usize;
            for (prev, prev_gain) in [(100 + trial as i32, 0.4f32), (15, 0.0), (period as i32 * 2, 0.75)] {
                let t0 = (maxp as i32 - lag).max(3 * minp);
                let mut t = t0;
                let g = pitch::remove_doubling(&buf, maxp as i32, minp, n as i32, &mut t, prev, prev_gain);
                if let Some((bt, r)) = bounds.remove_doubling(minp, t0, prev, prev_gain) {
                    assert_eq!(bt, t, "lag, n {n} trial {trial}");
                    assert!(r.lo <= g && g <= r.hi, "gain {g} not in {r:?}, n {n} trial {trial}");
                    gains += (r.hi - r.lo < 1e-3) as usize; // wide in a quiet window

                }
            }
        }
        (searches, gains)
    }

    #[test]
    fn answers_match_the_port() {
        for n in [960usize, 480, 240, 120] {
            let (searches, gains) = compare(n, 1200);
            // the fast path has to be the one tested
            assert!(!bound::enabled_any_mode() || (searches > 200 && gains > 400), "n {n}: {searches}, {gains}");
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn answers_match_the_port_in_stock_mode() {
        if !crate::arch::stock_x86::supported() {
            return;
        }
        use crate::arch::stock_x86::{KernelMode, ModeGuard};
        let _stock = ModeGuard::new(KernelMode::Stock);
        for n in [960usize, 240] {
            compare(n, 1200);
        }
    }
}
