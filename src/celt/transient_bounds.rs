//! `transient_analysis` from bounds.
//!
//! The function filters the frame, adds up energies and runs two masking recursions, one sample
//! after the other, but only integers leave it: each masked energy is scaled, truncated and looked
//! up in a table, and the sum of these goes through an integer division and a few thresholds. Here
//! the same recursions run four samples at a time, in another order of operations, with a bound on
//! the distance to the libopus values. That gives an interval for each channel's metric, and
//! nearly always the whole interval leads to the same answer. The port runs when it does not.
//!
//! The recursions, `a^4` and all other factors being exact in `f32`:
//! - high-pass `(1 - z^-1)^2 / (1 - z^-1 + z^-2 / 2)`: times `1 + z^-1 + z^-2 / 2` above and below
//!   it is `(1 - z^-1 - z^-2 / 2 + z^-4 / 2) / (1 + z^-4 / 4)`;
//! - masking `m[i] = t[i] + a m[i - 1]` is `(t[i] + a t[i-1]) + a^2 (t[i-2] + a t[i-3]) + a^4 m[i-4]`.
//!
//! The bound, with `u = 2^-24`, `X = max |x|` and `Y >= max |y|` for the filter output `y`:
//! - The state of the port's filter is at most `X + Y` and `2 X + Y`. Its roundings, `3 X + 2 Y`
//!   and `2 X + Y` (in `u`) a sample, reach the output with a gain of at most 10/3 and 5/3, and
//!   that is rounded once more: `13.4 X + 9.4 Y`. The filter here adds up terms of at most 2, 1
//!   and `3 X`, then `Y`, with a gain of 4/3: `8 X + 1.4 Y`. So the two outputs differ by at most
//!   `e = (22 X + 11 Y) u` at any sample.
//! - A masked energy is a sum of `w y^2` with weights that add up to at most 2, so its root is a
//!   weighted norm of `y`, and moves by at most `sqrt(2) e`; the root of the total energy, a norm
//!   over `2 n` samples (`n` pairs), by at most `sqrt(2 n) e`.
//! - All terms being positive, rounding the energies is relative: at most two roundings a step of
//!   either recursion for the port, `(4 n + 8) u`, and `(n + 14) u` here; `(n + 4) u` and
//!   `(n / 4 + 6) u` for the total. The scaled energy is `t = tmp / sqrt(total * max)`, up to
//!   constants, and a few roundings: `(5 n + 22 + (5 n + 22 + 1.25 n + 10) / 2 + 10) u` in all,
//!   less than `(8.5 n + 60) u`.

use crate::arch::bound;
use crate::arch::v4::V4;

/// Pairs of samples in the longest frame, `(960 + 120) / 2`, and some.
const MAX: usize = 544;
const PAD: usize = 4;
const U: f32 = f32::EPSILON / 2.0;

/// The smallest and the largest value a number can have.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Bounds {
    pub(super) lo: i32,
    pub(super) hi: i32,
}

/// `unmask_metric` of each channel, or `None` where the bounds do not hold (silence, NaN) or say
/// nothing. `forward_decay` is 1/16 or 1/32.
pub(super) fn unmask_bounds<const C: usize>(
    chs: [&[f32]; C],
    forward_decay: f32,
    inv_table: &[u8; 128],
) -> Option<[Bounds; C]> {
    let n = chs[0].len() / 2;
    if !bound::enabled_any_mode() || !(24..=MAX).contains(&n) || !n.is_multiple_of(4) || chs.iter().any(|x| x.len() != 2 * n) {
        return None;
    }
    // the energies of the pairs, zeros before the first and after the last
    let mut t = [[0.0f32; PAD + MAX + PAD]; C];
    let mut out = [Bounds { lo: 0, hi: 0 }; C];
    let (mut e, mut total) = ([0.0f32; C], [0.0f32; C]);
    for c in 0..C {
        let (x_max, sum) = high_pass_energies(chs[c], &mut t[c][PAD..PAD + n]);
        // the first 12 samples count for nothing, but their errors live on
        let first: f32 = t[c][PAD..PAD + 6].iter().sum();
        t[c][PAD..PAD + 6].fill(0.0);
        total[c] = sum;
        let y_max = 1.01f32 * (sum + first).sqrt();
        e[c] = (22.0f32 * x_max + 11.0f32 * y_max) * U + 1e-18f32;
        // NaN fails
        if !(sum > 1e-6 && sum < 1e25 && x_max < 1e15) {
            return None;
        }
    }
    let max = mask(&mut t, n, 1.0 - forward_decay);
    for c in 0..C {
        out[c] = metric(&t[c][PAD..PAD + n], forward_decay * 0.125, total[c], max[c], e[c], inv_table)?;
    }
    Some(out)
}

/// The high-pass, and the energies of its output in pairs. Returns `max |x|` and the sum of the
/// energies but the first six.
#[inline(always)]
fn high_pass_energies(x: &[f32], t: &mut [f32]) -> (f32, f32) {
    let quarter = V4::splat(-0.25);
    let minus_half = V4::splat(-0.5);
    let zero = V4::splat(0.0);
    let (mut y, mut sum, mut big) = (zero, zero, zero);
    // `v` is `x[i..i + 4]`, the others the same 1, 2 and 4 samples before
    let mut step = |v: V4, v1: V4, v2: V4, v4: V4| {
        big = big.max(v.abs());
        y = v.sub(v1).add_mul(v2.sub(v4), minus_half).add_mul(y, quarter);
        y
    };
    let mut head = [0.0f32; 12];
    head[4..].copy_from_slice(&x[..8]);
    let at = |x: &[f32], i: usize| V4::load(x[i..].first_chunk().unwrap());
    let mut store = |i: usize, a: V4, b: V4| {
        let [even, odd] = a.unzip(b);
        let p = zero.add_mul(odd, odd).add_mul(even, even);
        p.store(t[i..].first_chunk_mut().unwrap());
        p
    };
    let a = step(at(&head, 4), at(&head, 3), at(&head, 2), at(&head, 0));
    let b = step(at(&head, 8), at(&head, 7), at(&head, 6), at(&head, 4));
    store(0, a, b);
    // pairs 4 to 7, of which the last two count
    let mut first = [0.0f32; 4];
    for (k, w) in x[4..].windows(12).step_by(8).enumerate() {
        let a = step(at(w, 4), at(w, 3), at(w, 2), at(w, 0));
        let b = step(at(w, 8), at(w, 7), at(w, 6), at(w, 4));
        let p = store(4 * k + 4, a, b);
        if k == 0 {
            first = p.to_array();
        } else {
            sum = sum.add(p);
        }
    }
    let m = big.to_array();
    (m.into_iter().fold(0.0, f32::max), sum.sums(zero)[0] + first[2] + first[3])
}

/// Both masking recursions in place, without their constant factors; the largest value of each channel.
#[inline(always)]
fn mask<const C: usize>(t: &mut [[f32; PAD + MAX + PAD]; C], n: usize, a: f32) -> [f32; C] {
    let at = |t: &[f32], i: usize| V4::load(t[i..].first_chunk().unwrap());
    let pow = |a: f32| [V4::splat(a), V4::splat(a * a), V4::splat(a * a * a * a)];
    let zero = V4::splat(0.0);
    // the channels side by side: each recursion waits for its last step
    let [a1, a2, a4] = pow(a);
    let mut m = [zero; C];
    let mut f = [[0.0f32; MAX + PAD]; C];
    for i in (0..n).step_by(4) {
        for c in 0..C {
            let w: &[f32; 7] = t[c][i + 1..].first_chunk().unwrap(); // from three before
            let near = at(w, 3).add_mul(at(w, 2), a1);
            let far = at(w, 1).add_mul(at(w, 0), a1);
            m[c] = near.add_mul(far, a2).add_mul(m[c], a4);
            m[c].store(f[c][i..].first_chunk_mut().unwrap());
        }
    }
    let [b1, b2, b4] = pow(0.875);
    let (mut m, mut big) = ([zero; C], [zero; C]);
    for i in (0..n).step_by(4).rev() {
        for c in 0..C {
            let w: &[f32; 7] = f[c][i..].first_chunk().unwrap();
            let near = at(w, 0).add_mul(at(w, 1), b1);
            let far = at(w, 2).add_mul(at(w, 3), b1);
            m[c] = near.add_mul(far, b2).add_mul(m[c], b4);
            big[c] = big[c].max(m[c]);
            m[c].store(t[c][PAD + i..].first_chunk_mut().unwrap());
        }
    }
    big.map(|b| b.to_array().into_iter().fold(0.0, f32::max))
}

/// `unmask_metric` for energies `scale * t`, their sum `total` and the largest `scale * max`, all
/// off by the errors of the module text, `e` for a sample.
#[inline(always)]
fn metric(t: &[f32], scale: f32, total: f32, max: f32, e: f32, inv_table: &[u8; 128]) -> Option<Bounds> {
    let n = t.len();
    let nf = n as f32;
    let e_tmp = 1.4143f32 * e;
    let (total, e_total) = (total.sqrt(), (2.0f32 * nf).sqrt() * e);
    let max = (scale * max).sqrt();
    if !(e_total < 0.05 * total && e_tmp < 0.05 * max) {
        return None;
    }
    // `64 * norm`, with the relative errors of everything
    let r = (8.5f32 * nf + 60.0) * U;
    let k = 64.0f32 * nf / (0.5f32 * nf).sqrt();
    let k_lo = k / ((total + e_total) * (max + e_tmp)) * (1.0 - r);
    let k_hi = k / ((total - e_total) * (max - e_tmp)) * (1.0 + r);
    // of each four, from the 12th, while `i < n - 5`
    let mut ids = [[0i32; 2]; MAX / 4];
    let count = (n - 5).div_ceil(4) - 3;
    for (id, t) in ids[..count].iter_mut().zip(t[12..].as_chunks::<4>().0) {
        let t = scale * t[0];
        let d = e_tmp * (2.0f32 * t.sqrt() + e_tmp);
        let (lo, hi) = (k_lo * (t - d + 1e-15), k_hi * (t + d + 1e-15));
        *id = [lo.clamp(0.0, 127.0) as i32, hi.clamp(0.0, 127.0) as i32];
    }
    let (mut lo, mut hi) = (0, 0);
    for id in &ids[..count] {
        // the table falls
        lo += inv_table[id[1] as usize & 127] as i32;
        hi += inv_table[id[0] as usize & 127] as i32;
    }
    let out = |unmask: i32| 64 * unmask * 4 / (6 * (n as i32 - 17));
    Some(Bounds { lo: out(lo), hi: out(hi) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celt::transient::{INV_TABLE, transient_unmask};

    /// The port's metric is in the interval, and the interval is short.
    #[test]
    fn bounds_hold_the_port() {
        if !bound::enabled_any_mode() {
            return;
        }
        let mut seed = 77u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let (mut runs, mut some, mut single, mut wide) = (0, 0, 0, 0);
        for trial in 0..6000usize {
            let n = [240usize, 360, 600, 1080][trial % 4];
            let amp = [1e4f32, 100.0, 1.0, 1e-2][trial / 4 % 4];
            // noise, with an attack, under a loud low tone, clicks in silence, nothing but a tone
            let kind = trial / 16 % 5;
            let (w, at) = (0.002 + 0.02 * (rnd() + 0.5), (n as f32 * (rnd() + 0.5)) as usize);
            let mut lp = 0.0f32;
            let mut signal = |second: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        lp += 0.3 * (rnd() - lp);
                        let tone = (i as f32 * w).sin();
                        let v = match kind {
                            0 => rnd(),
                            1 => lp * if i < at { 0.01 } else { 1.0 },
                            2 => tone + 0.01 * lp,
                            3 => ((i + 7) % 97 == 0) as u8 as f32,
                            _ => tone,
                        };
                        amp * (v + second * rnd())
                    })
                    .collect()
            };
            let x = [signal(0.0), signal(0.01)];
            let decay = [0.0625f32, 0.03125][trial % 2];
            for fma in [false, true] {
                let port = transient_unmask([&x[0], &x[1]], decay, fma);
                runs += 2;
                let Some(b) = unmask_bounds([&x[0], &x[1]], decay, &INV_TABLE) else { continue };
                for (b, p) in b.iter().zip(port) {
                    assert!(b.lo <= p && p <= b.hi, "trial {trial} kind {kind} n {n}: {b:?} {p}");
                    some += 1;
                    single += (b.lo == b.hi) as usize;
                    wide += (b.hi - b.lo > 3) as usize;
                }
            }
        }
        println!("{runs} metrics, {some} with bounds, {single} exact, {wide} wider than 3");
        assert!(some * 100 > runs * 80 && single * 100 > some * 70, "{runs} {some} {single} {wide}");
    }

    /// Nothing to say about silence, NaN and infinity.
    #[test]
    fn no_bounds_without_a_scale() {
        for v in [0.0f32, f32::NAN, f32::INFINITY, 1e30] {
            let mut x = vec![0.0f32; 1080];
            x[500] = v;
            assert_eq!(unmask_bounds([&x], 0.0625, &INV_TABLE), None, "{v}");
        }
    }
}
