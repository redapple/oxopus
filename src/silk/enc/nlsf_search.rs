//! The second stage of `silk_NLSF_encode` with a branch-and-bound over its survivors.
//!
//! libopus runs the delayed-decision quantiser on every survivor of the first stage and keeps the
//! one with the lowest rate-distortion value. The value of a search only grows from coefficient to
//! coefficient, so a survivor can be dropped, unsearched or half-way, once what it has plus a lower
//! bound on what is missing is above the best value found. The result is the same.
//!
//! The lower bound. With `x[i]` the input (Q10), `p[i]` the prediction factor and `d[i]` the
//! error of the output, the residual index `k` of coefficient `i` has the level
//! `L(k) = x[i] - d[i] - floor(p[i] (x[i+1] - d[i+1]))`, so with `e[i] = x[i] - p[i] x[i+1]`
//! `|L(k) - e[i]| <= |p[i] d[i+1] - d[i]| + 1`: to land on a level away from `e[i]`, two errors
//! have to make up for it, and by Cauchy-Schwarz
//! `a d[i]^2 + b d[i+1]^2 >= (|L(k) - e[i]| - 1)^2 / (1 / a + p[i]^2 / b)`.
//! The value of a search is the sum of `w[i] d[i]^2 + cost(k[i])`. Every error is in two of the
//! inequalities; giving each half of its weight (all of it to `d[0]`, which is in one) and taking
//! the best level for each coefficient bounds the sum from below. In practice at 78%.

use super::nlsf::{MAX_SURVIVORS, DdInput, DdShared, MAX_AMP_EXT, SearchLane};
use crate::arch::v4::V4;
use crate::silk::codebooks::NlsfCb;
use crate::silk::define::MAX_LPC_ORDER;

const N: usize = MAX_LPC_ORDER;
/// Searches side by side, each a chain of its own.
const LANES: usize = 4;
/// Sums stay below this, so that none overflows.
const LIMIT: i32 = 1 << 29;

/// The largest error without clamping: residuals inside the range of the levels are at most this
/// far from both candidates (see the test).
#[inline]
fn max_error(step_q16: i32) -> i32 {
    (step_q16 * 11 / 10) / 64 + 2
}

/// The terms of the bound for one survivor, by coefficient (0 from the order up), or `None` where a
/// sum could overflow.
#[inline(always)]
fn lower_bound(d: &DdInput, usual: i32, sh: &DdShared, order: usize) -> Option<[i32; N]> {
    let row = d.cb;
    // half of every weight, of 1 above the order, where all else is 0
    let mut w = [0.5f32; N + 1];
    let mut x = [0.0f32; N + 1];
    let (mut w_low, mut w_sum, mut span) = (i16::MAX, 0i32, 0i32);
    for &w in &d.w_q5[..order] {
        w_low = w_low.min(w);
        w_sum += w as i32;
    }
    for (w, &q5) in w.iter_mut().zip(&d.w_q5[..order]) {
        *w = 0.5 * q5 as f32;
    }
    for (x, &q10) in x.iter_mut().zip(&d.x_q10) {
        *x = q10 as f32;
    }
    for i in 0..N - 1 {
        span = span.max((d.x_q10[i] as i32).abs() + (d.x_q10[i + 1] as i32).abs());
    }
    // A residual is at most `span`, the error of the output before and 1 for rounding down. Up
    // to `usual` above level 9 its index is clamped, and its error is at most `usual` as well: so
    // is every error, by induction.
    let top = sh.level[2 * MAX_AMP_EXT as usize - 1];
    let high = w_sum as f32 * (usual * usual) as f32 + (sh.max_cost() * N as i32) as f32;
    // no weight or cost may be negative either (`mu_q20` is above 0)
    if w_low < 1 || sh.mu_q20 <= 0 || span + 1 > top || high > LIMIT as f32 {
        return None;
    }
    // in units of `mu_q20`, rounded down, and a little more for the roundings here
    let mu = V4::splat(sh.mu_q20 as f32 * 0.99999);
    let per_mu = V4::splat(1.0 / sh.mu_q20 as f32);
    let zero = V4::splat(0.0);
    let slack = V4::splat(1.01);
    let mut terms = [0i32; N];
    for i in (0..N).step_by(4) {
        let at = |a: &[f32], i: usize| V4::load(a[i..].first_chunk().unwrap());
        let (p, a, b) = (at(&row.pred, i), at(&w, i), at(&w, i + 1));
        // all of `w[0]`, which is in one inequality only
        let a = if i == 0 { a.add(V4::load(&[w[0], 0.0, 0.0, 0.0])) } else { a };
        let e = at(&x, i).sub(p.mul(at(&x, i + 1)));
        let h = a.mul(b).mul(per_mu).div(b.add_mul(p.mul(p), a));
        // Levels -2 to 2 one by one; 3 with its cost, the lowest of all from 3 up. Those are
        // further away from any `e` below it, and any `e` above counts as no distance. The same
        // for -3.
        let level = |k: i32| V4::splat(sh.level[(MAX_AMP_EXT + k) as usize] as f32);
        let value = |k: i32, away: V4| {
            let away = away.sub(slack).max(zero);
            at(&row.rates[(k + 3) as usize], i).add_mul(away.mul(away), h)
        };
        let mut low = value(-3, e.sub(level(-3))).min(value(3, level(3).sub(e)));
        for k in -2..=2 {
            low = low.min(value(k, e.sub(level(k)).abs()));
        }
        for (t, v) in terms[i..].iter_mut().zip(low.mul(mu).to_array()) {
            *t = v as i32;
        }
    }
    Some(terms)
}

/// The best survivor: its place in `inp`, its value with `extra` (the cost of its first-stage
/// index), its indices in `out`. The first one wins a tie, as in the reference. `None`, for the
/// plain way, if any survivor has no bound.
pub(super) fn best_survivor(
    out: &mut [i8; N],
    inp: &[DdInput],
    extra: &[i32],
    cb: &NlsfCb,
    sh: &DdShared,
    order: usize,
) -> Option<(usize, i32)> {
    let n = inp.len();
    assert!(n <= MAX_SURVIVORS && extra.len() == n && (3..=N).contains(&order));
    let usual = max_error(cb.quant_step_size_q16);
    let mut terms = [[0i32; N]; MAX_SURVIVORS];
    let mut total = [i32::MAX; MAX_SURVIVORS];
    for s in 0..n {
        terms[s] = lower_bound(&inp[s], usual, sh, order)?;
        if extra[s] < 0 || extra[s] > LIMIT {
            return None;
        }
        total[s] = terms[s].iter().sum::<i32>() + extra[s];
    }
    // Survivors are dropped once they are above the best value so far. To begin with, that of a
    // plain quantisation of the most promising one is a good guess: if a search ends at or below
    // it, so does the best one, and none was dropped wrongly. If none does, all start again.
    let first = (0..n).min_by_key(|&s| total[s])?;
    let guess = single_path(&inp[first], sh, order) + extra[first];
    let mut run = |guess: i32| branch_and_bound(out, inp, extra, sh, order, &terms, total, guess);
    let best = run(guess).or_else(|| run(i32::MAX));
    best.map(|(value, s)| (s, value))
}

/// The best value at or below `limit`, and its survivor.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn branch_and_bound(
    out: &mut [i8; N],
    inp: &[DdInput],
    extra: &[i32],
    sh: &DdShared,
    order: usize,
    terms: &[[i32; N]; MAX_SURVIVORS],
    mut total: [i32; MAX_SURVIVORS],
    limit: i32,
) -> Option<(i32, usize)> {
    // at first above any survivor of the same value
    let mut best = (limit, usize::MAX);
    // the most promising one not started yet, if it can still win
    let mut next = |best: i32| {
        let (mut s, mut low) = (0, i32::MAX);
        for (i, &t) in total.iter().enumerate() {
            (s, low) = if t < low { (i, t) } else { (s, low) };
        }
        total[s] = i32::MAX;
        (low <= best && low != i32::MAX).then_some(s)
    };
    let mut lanes = [const { SearchLane::EMPTY }; LANES];
    let mut rests = [[0i32; N]; LANES];
    let mut start = |lane: &mut SearchLane, rest: &mut [i32; N], best: i32| {
        let Some(s) = next(best) else { return false };
        lane.start(&inp[s], s, sh, order);
        // `rest[i]`: what coefficients below `i` add at least once `i` is done. Without the term
        // of `i - 1`, which takes half of an error already paid for.
        let mut sum = extra[s];
        rest[0] = sum;
        rest[1] = sum;
        for i in 2..N {
            sum += terms[s][i - 2];
            rest[i] = sum;
        }
        true
    };
    let mut running = 0;
    while running < LANES && start(&mut lanes[running], &mut rests[running], best.0) {
        running += 1;
    }
    while running > 0 {
        let mut k = 0;
        while k < running {
            let lane = &mut lanes[k];
            let s = lane.survivor;
            let (i, low) = lane.step(&inp[s], sh);
            // the whole value once `i` is 0
            let low = low + rests[k][i];
            let done = i == 0;
            if done && (low, s) < best {
                best = (low, s);
                lane.indices(out, order);
            }
            if (done || low > best.0) && !start(lane, &mut rests[k], best.0) {
                running -= 1;
                lanes.swap(k, running);
                rests.swap(k, running);
                continue; // the lane now in place `k`
            }
            k += 1;
        }
    }
    (best.1 != usize::MAX).then_some(best)
}

/// The value of taking the better of the two candidates of each coefficient.
fn single_path(d: &DdInput, sh: &DdShared, order: usize) -> i32 {
    let (mut value, mut prev) = (0, 0);
    for i in (0..order).rev() {
        let pred = (d.cb.pred_q8[i] as i32 * prev) >> 8;
        let ((v0, o0), (v1, o1)) = sh.candidates(d.x_q10[i] as i32 - pred, d.w_q5[i] as i32, d.cb.row[i] as usize);
        let low = v1 < v0;
        value += std::hint::select_unpredictable(low, v1, v0);
        prev = pred + std::hint::select_unpredictable(low, o1, o0);
    }
    value
}

#[cfg(test)]
mod tests {
    use super::super::nlsf::{ROWS_NB_MB, ROWS_WB, best_survivor_plain};
    use super::*;
    use crate::silk::codebooks::{CB_NB_MB, CB_WB};
    use crate::silk::fixed::smulbb;

    /// `max_error`, for every residual that needs no clamping.
    #[test]
    fn errors_are_small() {
        for cb in [&CB_NB_MB, &CB_WB] {
            let sh = DdShared::new(cb, 1000);
            let top = sh.level[2 * MAX_AMP_EXT as usize - 1];
            for res in -top - 1..=top + 1 {
                let k = smulbb(cb.inv_quant_step_size_q6 as i32, res) >> 16;
                assert!((-MAX_AMP_EXT..MAX_AMP_EXT).contains(&k), "{res}");
                let t = (k + MAX_AMP_EXT) as usize;
                let worst = (res - sh.level[t]).abs().max((res - sh.level[t + 1]).abs());
                assert!(worst <= max_error(cb.quant_step_size_q16), "{res}: {worst}");
            }
        }
    }

    /// The bounds are below the values, and the best survivor is the one of the full search.
    #[test]
    fn best_survivor_matches_the_full_search() {
        let mut seed = 9u32;
        let mut rnd = |n: i32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) % n as u32) as i32
        };
        let (mut runs, mut bounded, mut ratio) = (0, 0, 0.0f64);
        for trial in 0..20_000 {
            let cb = [&CB_NB_MB, &CB_WB][trial % 2];
            let order = cb.order;
            let sh = DdShared::new(cb, [1048, 2000, 3146, 4719][trial / 2 % 4]);
            let rows = [&ROWS_NB_MB, &ROWS_WB][trial % 2];
            let n = [1usize, 2, 4, 5, 8, 12, 16][trial / 8 % 7];
            let amp = [1, 60, 200, 600, 900][trial / 56 % 5];
            let weight = [2, 60, 700, 32767][trial / 280 % 4];
            let mut inp = [DdInput { x_q10: [0; N], w_q5: [0; N], cb: &rows[0] }; MAX_SURVIVORS];
            for d in inp[..n].iter_mut() {
                d.cb = &rows[rnd(32) as usize];
                for i in 0..order {
                    d.x_q10[i] = (rnd(2 * amp + 1) - amp) as i16;
                    d.w_q5[i] = 1 + rnd(weight) as i16;
                }
            }
            // ties, in the values too
            if trial % 5 == 0 {
                inp[n - 1] = inp[0];
            }
            let extra: Vec<i32> = (0..n).map(|_| if trial % 3 == 0 { 0 } else { rnd(1_000_000) }).collect();
            let inp = &inp[..n];
            let (mut a, mut b) = ([0i8; N], [0i8; N]);
            let want = best_survivor_plain(&mut a, inp, &extra, &sh, order);
            for (s, d) in inp.iter().enumerate() {
                if let Some(terms) = lower_bound(d, max_error(cb.quant_step_size_q16), &sh, order) {
                    let total = terms.iter().sum::<i32>();
                    let (_, v) = best_survivor_plain(&mut b, &[*d], &[0], &sh, order);
                    assert!(total <= v, "trial {trial}, survivor {s}: {} above {v}", total);
                    ratio += total as f64 / v.max(1) as f64;
                    bounded += 1;
                }
                runs += 1;
            }
            if let Some(got) = best_survivor(&mut b, inp, &extra, cb, &sh, order) {
                assert_eq!((got, b), (want, a), "trial {trial}");
            }
        }
        println!("{bounded} of {runs} with a bound, at {:.2} of the value", ratio / bounded as f64);
        assert!(bounded * 2 > runs);
    }
}
