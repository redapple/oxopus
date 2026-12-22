//! Transient analysis of `celt_encoder.c` (`transient_analysis`): a high-pass, per-pair
//! energies and forward / backward masking recursions decide whether a frame is coded with
//! short blocks, and give the `tf_estimate` that steers the TF resolution. The fast-mode
//! variants (blocked scans, `transient_energy_fast`) live here too.

use crate::arch::mathops::max32;

/// Per-channel part of `transient_analysis`: the (non-negative) `unmask`
/// metric, for `C` channels in lock-step. Each channel keeps exactly the
/// scalar operation order; running the channels (and the high-pass and energy
/// stages) side by side only gives the CPU independent recurrences to overlap.
fn transient_unmask<const C: usize>(chs: [&[f32]; C], forward_decay: f32) -> [i32; C] {
    if crate::arch::stock_x86::arm_fma() {
        transient_unmask_f::<C, true>(chs, forward_decay)
    } else {
        transient_unmask_f::<C, false>(chs, forward_decay)
    }
}

/// `transient_unmask` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
fn transient_unmask_f<const C: usize, const F: bool>(chs: [&[f32]; C], forward_decay: f32) -> [i32; C] {
    const INV_TABLE: [u8; 128] = [
        255, 255, 156, 110, 86, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25, 23, 22, 21, 20, 19, 18, 17, 16, 16, 15, 15,
        14, 13, 13, 12, 12, 12, 12, 11, 11, 11, 10, 10, 10, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2,
    ];
    let len = chs[0].len();
    let len2 = len / 2;
    // len2 = (N + overlap) / 2 <= 540
    let mut tmp = [[0.0f32; 544]; C];
    assert!(len2 <= 544);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if crate::arch::stock_x86::fast() && len2 >= 16 {
        let mut out = [0i32; C];
        for c in 0..C {
            let (mean, max_e) = transient_energy_fast(&chs[c][..2 * len2], forward_decay, &mut tmp[c][..len2]);
            out[c] = unmask_metric(&tmp[c][..len2], mean, max_e, &INV_TABLE);
        }
        return out;
    }
    // stock arm64: the four `a + b*c` of the C loops below are fused (clang)
    let fma = F;
    let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
    let (mut mem0, mut mem1) = ([0.0f32; C], [0.0f32; C]);
    let mut mean = [0.0f32; C];
    let mut memf = [0.0f32; C];
    // High-pass (y = x[i] + mem0 ...) and the pairwise energy with its
    // forward-masking recursion. The first 12 filtered samples are zeroed.
    for i in 0..len2 {
        for c in 0..C {
            let mut y = [0.0f32; 2];
            for k in 0..2 {
                let x = chs[c][2 * i + k];
                y[k] = mem0[c] + x;
                let mem00 = mem0[c];
                mem0[c] = mad(0.5f32, mem1[c], mem0[c] - x);
                mem1[c] = x - mem00;
            }
            if 2 * i < 12 {
                y = [0.0, 0.0];
            }
            let x2 = mad(y[0], y[0], y[1] * y[1]);
            mean[c] += x2;
            memf[c] = mad(1.0f32 - forward_decay, memf[c], x2);
            tmp[c][i] = forward_decay * memf[c];
        }
    }
    let mut memb = [0.0f32; C];
    let mut max_e = [0.0f32; C];
    for i in (0..len2).rev() {
        for c in 0..C {
            memb[c] = mad(0.875f32, memb[c], tmp[c][i]);
            tmp[c][i] = 0.125f32 * memb[c];
            max_e[c] = max32(max_e[c], 0.125f32 * memb[c]);
        }
    }
    let mut out = [0i32; C];
    for c in 0..C {
        out[c] = unmask_metric(&tmp[c][..len2], mean[c], max_e[c], &INV_TABLE);
    }
    out
}

fn unmask_metric(tmp: &[f32], mean: f32, max_e: f32, inv_table: &[u8; 128]) -> i32 {
    let len2 = tmp.len();
    let m = (((mean * max_e) as f64 * 0.5f64) * len2 as f64).sqrt() as f32;
    let norm = len2 as f32 / (1e-15f32 + m);
    let mut unmask: i32 = 0;
    let mut i = 12;
    while i < len2 - 5 {
        // floor(), then MIN(127, MAX(0, .)) with f64 min/max (NaN -> 127), without libm
        let t = 64.0f32 * norm * (tmp[i] + 1e-15f32);
        let id = if t.is_nan() || t >= 127.0 {
            127
        } else if t < 0.0 {
            0
        } else {
            t as i32
        };
        unmask += inv_table[id as usize] as i32;
        i += 4;
    }
    64 * unmask * 4 / (6 * (len2 as i32 - 17))
}

/// Fast mode: sum in eight lanes (reassociated).
#[inline(always)]
pub(crate) fn sum8(v: &[f32]) -> f32 {
    let mut a = [0.0f32; 8];
    let (ch, rest) = v.as_chunks::<8>();
    for c in ch {
        for k in 0..8 {
            a[k] += c[k];
        }
    }
    let mut t = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
    for &r in rest {
        t += r;
    }
    t
}

/// Fast mode: the transient high-pass, pair energies and the forward / backward masking
/// recursions of `transient_unmask` for one channel as blocked scans. Writes the masked
/// energy to `tmp`, returns (mean, max_e).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn transient_energy_fast(x: &[f32], forward_decay: f32, tmp: &mut [f32]) -> (f32, f32) {
    use crate::arch::fast::{lin_rec2, max_pos, pair_energy, rev_scale, with_scratch};
    with_scratch(|sc| {
        let (u, rest) = sc.split_at_mut(1088);
        let (s, rest) = rest.split_at_mut(1088);
        let (e, rest) = rest.split_at_mut(544);
        let f = &mut rest[..544];
        let n = x.len();
        let len2 = n / 2;
        // m0[k+1] = m0[k] - 0.5 m0[k-1] + 0.5 x[k-1] - x[k]; y[k] = m0[k] + x[k] (m0[0] = 0)
        u[0] = -x[0];
        for k in 1..n {
            u[k] = 0.5f32 * x[k - 1] - x[k];
        }
        lin_rec2(1.0, -0.5, &u[..n], &mut s[..n], (0.0, 0.0));
        // y into u: y[0] = x[0], y[k] = s[k-1] + x[k]
        u[0] = x[0];
        for k in 1..n {
            u[k] = s[k - 1] + x[k];
        }
        pair_energy(&u[..2 * len2], &mut e[..len2]);
        e[..6.min(len2)].fill(0.0);
        let mean = sum8(&e[..len2]);
        lin_rec2(1.0f32 - forward_decay, 0.0, &e[..len2], &mut f[..len2], (0.0, 0.0));
        // backward: memb[i] = fd * f[i] + 0.875 memb[i+1], on the reversed sequence
        rev_scale(&f[..len2], &mut e[..len2], forward_decay);
        lin_rec2(0.875, 0.0, &e[..len2], &mut f[..len2], (0.0, 0.0));
        rev_scale(&f[..len2], &mut tmp[..len2], 0.125);
        (mean, max_pos(&tmp[..len2]))
    })
}

/// `transient_analysis` (float build). Returns (is_transient, tf_estimate,
/// tf_chan, weak_transient); weak transients only exist in hybrid mode.
pub(crate) fn transient_analysis(
    chs: &[crate::arch::scratch::Buf],
    tone_freq: f32,
    toneishness: f32,
    allow_weak: bool,
) -> (bool, f32, usize, bool) {
    let mut mask_metric: i32 = 0;
    let mut tf_chan = 0usize;
    // more conservative forward masking (3.3 dB/ms) at low bitrate in hybrid mode
    let forward_decay = if allow_weak { 0.03125f32 } else { 0.0625f32 };
    let unmasks = if chs.len() == 2 {
        let u = transient_unmask([&chs[0][..], &chs[1][..]], forward_decay);
        [u[0], u[1]]
    } else {
        [transient_unmask([&chs[0][..]], forward_decay)[0], 0]
    };
    for c in 0..chs.len() {
        let unmask = unmasks[c];
        if unmask > mask_metric {
            tf_chan = c;
            mask_metric = unmask;
        }
    }
    let mut is_transient = mask_metric > 200;
    if toneishness > 0.98f32 && tone_freq < 0.026f32 {
        is_transient = false;
        mask_metric = 0;
    }
    let mut weak = false;
    if allow_weak && is_transient && mask_metric < 600 {
        is_transient = false;
        weak = true;
    }
    let tf_max = max32(0.0, ((27 * mask_metric) as f64).sqrt() as f32 - 42.0f32);
    let tfm = if 163.0f32 < tf_max { 163.0f32 } else { tf_max };
    let v = ((0.0069f64 as f32 * tfm) as f64 - 0.139f64).max(0.0);
    (is_transient, v.sqrt() as f32, tf_chan, weak)
}
