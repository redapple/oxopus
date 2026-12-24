//! Per-frame band decisions of `celt_encoder.c`: `dynalloc_analysis` (band boosts and the
//! tonal-smoothing / noise-floor estimate behind them), `tf_analysis` (time-frequency
//! resolution per band) and `spreading_decision`. All float-build ports that keep the
//! C operation order.

use crate::celt::bands::haar1_to;
use crate::arch::mathops::{floor_i32, max32, min32};
use crate::celt::tables::{EBANDS, EMEANS, NB_EBANDS, TF_SELECT_TABLE};

fn median_of_5(x: &[f32]) -> f32 {
    let t2 = x[2];
    let (mut t0, mut t1) = if x[0] > x[1] { (x[1], x[0]) } else { (x[0], x[1]) };
    let (mut t3, mut t4) = if x[3] > x[4] { (x[4], x[3]) } else { (x[3], x[4]) };
    if t0 > t3 {
        std::mem::swap(&mut t0, &mut t3);
        std::mem::swap(&mut t1, &mut t4);
    }
    let min = |a: f32, b: f32| if a < b { a } else { b };
    if t2 > t1 {
        if t1 < t3 {
            min(t2, t3)
        } else {
            min(t4, t1)
        }
    } else if t2 < t3 {
        min(t1, t3)
    } else {
        min(t2, t4)
    }
}

fn median_of_3(x: &[f32]) -> f32 {
    let (t0, t1) = if x[0] > x[1] { (x[1], x[0]) } else { (x[0], x[1]) };
    let t2 = x[2];
    if t1 < t2 {
        t1
    } else if t0 < t2 {
        t2
    } else {
        t0
    }
}

/// Output of `dynalloc_analysis`.
pub struct Dynalloc {
    pub offsets: [i32; NB_EBANDS],
    pub importance: [i32; NB_EBANDS],
    pub spread_weight: [i32; NB_EBANDS],
    pub max_depth: f32,
    pub tot_boost: i32,
}

/// `dynalloc_analysis` for CBR, no surround mask / analysis info,
/// `lsb_depth` 24. `band_log_e*` and `old_band_e` hold `ch` channels back to
/// back (`NB_EBANDS` apiece).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dynalloc_analysis(
    ch: usize,
    band_log_e: &[f32],
    band_log_e2: &[f32],
    old_band_e: &[f32],
    lm: usize,
    effective_bytes: i32,
    is_transient: bool,
    tone_freq: f32,
    toneishness: f32,
    vbr: Option<bool>,
    lsb_depth: i32,
    leak_boost: Option<&[u8; 19]>,
    start: usize,
    end: usize,
) -> Dynalloc {
    use crate::celt::modes::LOGN;
    const NB: usize = NB_EBANDS;
    let mut d = Dynalloc {
        offsets: [0; NB_EBANDS],
        importance: [0; NB_EBANDS],
        spread_weight: [0; NB_EBANDS],
        max_depth: -31.9f32,
        tot_boost: 0,
    };
    let mut noise_floor = [0.0f32; NB];
    for i in 0..end {
        let ii = (i + 5) as f32;
        noise_floor[i] = if crate::arch::stock_x86::arm_fma() {
            // clang (arm64): the first and last products fused onto the running sum
            (0.0062f32 * ii)
                .mul_add(ii, 0.0625f32.mul_add(LOGN[i] as f32, 0.5f32) + ((9 - lsb_depth) as f32) - EMEANS[i])
        } else {
            0.0625f32 * (LOGN[i] as f32) + 0.5f32 + ((9 - lsb_depth) as f32) - EMEANS[i] + 0.0062f32 * ii * ii
        };
    }
    for c in 0..ch {
        for i in 0..end {
            d.max_depth = max32(d.max_depth, band_log_e[c * NB + i] - noise_floor[i]);
        }
    }
    {
        let mut mask = [0.0f32; NB];
        let mut sig = [0.0f32; NB];
        for i in 0..end {
            mask[i] = band_log_e[i] - noise_floor[i];
        }
        if ch == 2 {
            for i in 0..end {
                mask[i] = max32(mask[i], band_log_e[NB + i] - noise_floor[i]);
            }
        }
        sig[..end].copy_from_slice(&mask[..end]);
        for i in 1..end {
            mask[i] = max32(mask[i], mask[i - 1] - 2.0f32);
        }
        for i in (0..end - 1).rev() {
            mask[i] = max32(mask[i], mask[i + 1] - 3.0f32);
        }
        for i in 0..end {
            let smr = sig[i] - max32(max32(0.0, d.max_depth - 12.0f32), mask[i]);
            let shift = ((-((0.5f32 + smr) as f64).floor() as i32).max(0)).min(5);
            d.spread_weight[i] = 32 >> shift;
        }
    }
    if effective_bytes >= 30 + 5 * lm as i32 {
        let mut follower = [0.0f32; 2 * NB];
        let mut last = 0usize;
        for c in 0..ch {
            let mut b3v = [0.0f32; NB];
            b3v[..end].copy_from_slice(&band_log_e2[c * NB..c * NB + end]);
            if lm == 0 {
                for i in 0..8 {
                    b3v[i] = max32(band_log_e2[c * NB + i], old_band_e[c * NB + i]);
                }
            }
            let b3 = &b3v[..];
            let f = &mut follower[c * NB..(c + 1) * NB];
            f[0] = b3[0];
            for i in 1..end {
                if b3[i] > b3[i - 1] + 0.5f32 {
                    last = i;
                }
                f[i] = min32(f[i - 1] + 1.5f32, b3[i]);
            }
            for i in (0..last).rev() {
                f[i] = min32(f[i], min32(f[i + 1] + 2.0f32, b3[i]));
            }
            let offset = 1.0f32;
            for i in 2..end - 2 {
                f[i] = max32(f[i], median_of_5(&b3[i - 2..]) - offset);
            }
            let tmp = median_of_3(&b3[0..]) - offset;
            f[0] = max32(f[0], tmp);
            f[1] = max32(f[1], tmp);
            let tmp = median_of_3(&b3[end - 3..]) - offset;
            f[end - 2] = max32(f[end - 2], tmp);
            f[end - 1] = max32(f[end - 1], tmp);
            for i in 0..end {
                f[i] = max32(f[i], noise_floor[i]);
            }
        }
        if ch == 2 {
            for i in start..end {
                // Consider 24 dB "cross-talk".
                follower[NB + i] = max32(follower[NB + i], follower[i] - 4.0f32);
                follower[i] = max32(follower[i], follower[NB + i] - 4.0f32);
                follower[i] = 0.5f32
                    * (max32(0.0, band_log_e[i] - follower[i]) + max32(0.0, band_log_e[NB + i] - follower[NB + i]));
            }
        } else {
            for i in start..end {
                follower[i] = max32(0.0, band_log_e[i] - follower[i]);
            }
        }
        let f = &mut follower[..NB];
        // surround_dynalloc is all zero: max(follower, 0) is a no-op here.
        for i in start..end {
            d.importance[i] = floor_i32(crate::arch::mathops::madd(
                13.0f32,
                crate::arch::mathops::celt_exp2(min32(f[i], 4.0f32)),
                0.5f32,
                crate::arch::stock_x86::arm_fma(),
            ));
        }
        // Non-transient CBR/CVBR frames: halve the dynalloc contribution.
        if (vbr.is_none() || vbr == Some(true)) && !is_transient {
            for v in f[start..end].iter_mut() {
                *v *= 0.5f32;
            }
        }
        for i in start..end {
            if i < 8 {
                f[i] *= 2.0;
            }
            if i >= 12 {
                f[i] *= 0.5f32;
            }
        }
        if toneishness > 0.98f32 {
            let freq_bin = (0.5f64 + (tone_freq * 120.0f32) as f64 / std::f64::consts::PI).floor() as i32;
            let eb = |i: usize| EBANDS[i] as i32;
            for i in start..end {
                if freq_bin >= eb(i) && freq_bin <= eb(i + 1) {
                    f[i] += 2.0f32;
                }
                if freq_bin >= eb(i) - 1 && freq_bin <= eb(i + 1) + 1 {
                    f[i] += 1.0f32;
                }
                if freq_bin >= eb(i) - 2 && freq_bin <= eb(i + 1) + 2 {
                    f[i] += 1.0f32;
                }
                if freq_bin >= eb(i) - 3 && freq_bin <= eb(i + 1) + 3 {
                    f[i] += 0.5f32;
                }
            }
            if freq_bin >= eb(end) {
                f[end - 1] += 2.0f32;
                f[end - 2] += 1.0f32;
            }
        }
        if let Some(lb) = leak_boost {
            for i in start..end.min(19) {
                f[i] = crate::arch::mathops::madd(1.0f32 / 64.0f32, lb[i] as f32, f[i], crate::arch::stock_x86::arm_fma());
            }
        }
        let mut tot_boost = 0i32;
        for i in start..end {
            f[i] = min32(f[i], 4.0f32);
            let width = (ch as i32 * (EBANDS[i + 1] - EBANDS[i]) as i32) << lm;
            let (boost, boost_bits);
            if width < 6 {
                boost = f[i] as i32;
                boost_bits = (boost * width) << 3;
            } else if width > 48 {
                boost = (f[i] * 8.0f32) as i32;
                boost_bits = ((boost * width) << 3) / 8;
            } else {
                boost = (f[i] * width as f32 / 6.0f32) as i32;
                boost_bits = (boost * 6) << 3;
            }
            // CBR and non-transient CVBR frames: limit dynalloc to 2/3 of the bits.
            let limit = vbr.is_none() || (vbr == Some(true) && !is_transient);
            if limit && (tot_boost + boost_bits) >> 3 >> 3 > 2 * effective_bytes / 3 {
                let cap = (2 * effective_bytes / 3) << 3 << 3;
                d.offsets[i] = cap - tot_boost;
                tot_boost = cap;
                break;
            } else {
                d.offsets[i] = boost;
                tot_boost += boost_bits;
            }
        }
        d.tot_boost = tot_boost;
    } else {
        d.importance = [13; NB_EBANDS];
    }
    d
}

/// `sum_i |a_k[i]|` of up to 6 equally long arrays, each one sequential sum in index order (as
/// `l1_metric`'s loop); the `N` independent chains run in one loop so they overlap instead of
/// each waiting for its own `fadd`.
#[inline(always)]
fn abs_sums_n<const N: usize>(a: &[&[f32]; 6], n: usize) -> [f32; 6] {
    let a: [&[f32]; N] = std::array::from_fn(|k| &a[k][..n]);
    let mut s = [0.0f32; N];
    for i in 0..n {
        for k in 0..N {
            s[k] += a[k][i].abs();
        }
    }
    let mut out = [0.0f32; 6];
    out[..N].copy_from_slice(&s);
    out
}

fn abs_sums_levels(a: &[&[f32]; 6], cnt: usize, n: usize) -> [f32; 6] {
    match cnt {
        1 => abs_sums_n::<1>(a, n),
        2 => abs_sums_n::<2>(a, n),
        3 => abs_sums_n::<3>(a, n),
        4 => abs_sums_n::<4>(a, n),
        5 => abs_sums_n::<5>(a, n),
        _ => abs_sums_n::<6>(a, n),
    }
}

/// The search of `tf_analysis` for the best level of one band.
pub(super) fn best_level_port(orig: &[f32], lm: usize, is_transient: bool, bias: f32, fma: bool) -> i32 {
    let lmi = lm as i32;
    let n = orig.len();
    let narrow = n == 1 << lm;
    // `l1_metric`: when in doubt, prefer good freq resolution (fused in stock arm64 mode, as clang builds it)
    let l1_metric = |sum: f32, b: i32| crate::arch::mathops::madd(b as f32 * bias, sum, sum, fma);
    // The levels of one band, as separate arrays so that their sums can run together: the band
    // itself, then (transient, not narrow) its Haar step at level `lm`, then the successive Haar
    // steps `k = 0..kmax` of the band. Each is written once, out of place.
    let mut buf = [[0.0f32; 176]; 5];
    let extra = is_transient && !narrow;
    let kmax = lmi + (!(is_transient || narrow)) as i32;
    let mut nb = 0; // buffers filled
    if extra {
        haar1_to(orig, &mut buf[0][..n], n >> lm, 1 << lm);
        nb = 1;
    }
    let chain = nb; // first buffer of the k = 0.. chain
    for k in 0..kmax as usize {
        let (done, rest) = buf.split_at_mut(chain + k);
        let src: &[f32] = if k == 0 { orig } else { &done[chain + k - 1][..n] };
        haar1_to(src, &mut rest[0][..n], n >> k, 1 << k);
        nb += 1;
    }
    let mut arrs: [&[f32]; 6] = [orig; 6];
    for (j, b) in buf[..nb].iter().enumerate() {
        arrs[1 + j] = &b[..n];
    }
    let sums = abs_sums_levels(&arrs, 1 + nb, n);
    let mut best_l1 = l1_metric(sums[0], if is_transient { lmi } else { 0 });
    let mut best_level = 0i32;
    if extra {
        let l1 = l1_metric(sums[1], lmi + 1);
        if l1 < best_l1 {
            best_l1 = l1;
            best_level = -1;
        }
    }
    for k in 0..kmax {
        let b = if is_transient { lmi - k - 1 } else { k + 1 };
        let l1 = l1_metric(sums[1 + chain + k as usize], b);
        if l1 < best_l1 {
            best_l1 = l1;
            best_level = k + 1;
        }
    }
    best_level
}

/// `tf_analysis` (mono, tf_chan = 0). Returns tf_select.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tf_analysis(
    len: usize,
    is_transient: bool,
    tf_res: &mut [i32],
    lambda: i32,
    x: &[f32],
    lm: usize,
    tf_estimate: f32,
    importance: &[i32],
) -> i32 {
    assert!(lm <= 3);
    let m1 = -0.25f32;
    let m2 = 0.5f32 - tf_estimate;
    let bias = 0.04f32 * if m1 > m2 { m1 } else { m2 };
    let lmi = lm as i32;
    let it = is_transient as usize;
    let fma = crate::arch::stock_x86::arm_fma();
    let mut metric = [0i32; NB_EBANDS];
    for i in 0..len {
        let bw = (EBANDS[i + 1] - EBANDS[i]) as usize;
        let narrow = bw == 1;
        let band = &x[(EBANDS[i] as usize) << lm..][..bw << lm];
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let level = super::tf_bounds::best_level(band, lm, is_transient, bias);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let level = None;
        let best_level = level.unwrap_or_else(|| best_level_port(band, lm, is_transient, bias, fma));
        metric[i] = if is_transient { 2 * best_level } else { -2 * best_level };
        if narrow && (metric[i] == 0 || metric[i] == -2 * lmi) {
            metric[i] -= 1;
        }
    }
    let t = |sel: usize, f: usize| TF_SELECT_TABLE[lm][4 * it + 2 * sel + f] as i32;
    let mut selcost = [0i32; 2];
    for sel in 0..2 {
        let mut cost0 = importance[0] * (metric[0] - 2 * t(sel, 0)).abs();
        let mut cost1 = importance[0] * (metric[0] - 2 * t(sel, 1)).abs() + if is_transient { 0 } else { lambda };
        for i in 1..len {
            let curr0 = cost0.min(cost1 + lambda);
            let curr1 = (cost0 + lambda).min(cost1);
            cost0 = curr0 + importance[i] * (metric[i] - 2 * t(sel, 0)).abs();
            cost1 = curr1 + importance[i] * (metric[i] - 2 * t(sel, 1)).abs();
        }
        selcost[sel] = cost0.min(cost1);
    }
    let tf_select = (selcost[1] < selcost[0] && is_transient) as usize;
    let mut cost0 = importance[0] * (metric[0] - 2 * t(tf_select, 0)).abs();
    let mut cost1 = importance[0] * (metric[0] - 2 * t(tf_select, 1)).abs() + if is_transient { 0 } else { lambda };
    let mut path0 = [0i32; NB_EBANDS];
    let mut path1 = [0i32; NB_EBANDS];
    for i in 1..len {
        let (from0, from1) = (cost0, cost1 + lambda);
        let curr0 = if from0 < from1 {
            path0[i] = 0;
            from0
        } else {
            path0[i] = 1;
            from1
        };
        let (from0, from1) = (cost0 + lambda, cost1);
        let curr1 = if from0 < from1 {
            path1[i] = 0;
            from0
        } else {
            path1[i] = 1;
            from1
        };
        cost0 = curr0 + importance[i] * (metric[i] - 2 * t(tf_select, 0)).abs();
        cost1 = curr1 + importance[i] * (metric[i] - 2 * t(tf_select, 1)).abs();
    }
    tf_res[len - 1] = if cost0 < cost1 { 0 } else { 1 };
    for i in (0..len - 1).rev() {
        tf_res[i] = if tf_res[i + 1] == 1 { path1[i + 1] } else { path0[i + 1] };
    }
    tf_select as i32
}

/// `spreading_decision` (mono, C = 1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn spreading_decision(
    c: usize,
    x: &[f32],
    average: &mut i32,
    last_decision: i32,
    hf_average: &mut i32,
    tapset_decision: &mut i32,
    update_hf: bool,
    end: usize,
    lm: usize,
    spread_weight: &[i32],
) -> i32 {
    let m = 1usize << lm;
    let n0 = x.len() / c;
    if m * (EBANDS[end] - EBANDS[end - 1]) as usize <= 8 {
        return 0;
    }
    let mut sum = 0i32;
    let mut nb_bands = 0i32;
    let mut hf_sum = 0i32;
    for ch in 0..c {
        for i in 0..end {
            let n = m * (EBANDS[i + 1] - EBANDS[i]) as usize;
            if n <= 8 {
                continue;
            }
            let mut tcount = [0i32; 3];
            for &v in &x[ch * n0 + m * EBANDS[i] as usize..][..n] {
                let x2n = (v * v) * n as f32;
                if x2n < 0.25f32 {
                    tcount[0] += 1;
                }
                if x2n < 0.0625f32 {
                    tcount[1] += 1;
                }
                if x2n < 0.015625f32 {
                    tcount[2] += 1;
                }
            }
            if i > NB_EBANDS - 4 {
                hf_sum += (32 * (tcount[1] + tcount[0])) / n as i32;
            }
            let ni = n as i32;
            let tmp = (2 * tcount[2] >= ni) as i32 + (2 * tcount[1] >= ni) as i32 + (2 * tcount[0] >= ni) as i32;
            sum += tmp * spread_weight[i];
            nb_bands += spread_weight[i];
        }
    }
    if update_hf {
        if hf_sum != 0 {
            hf_sum /= c as i32 * (4 + end as i32 - NB_EBANDS as i32);
        }
        *hf_average = (*hf_average + hf_sum) >> 1;
        hf_sum = *hf_average;
        if *tapset_decision == 2 {
            hf_sum += 4;
        } else if *tapset_decision == 0 {
            hf_sum -= 4;
        }
        *tapset_decision = if hf_sum > 22 {
            2
        } else if hf_sum > 18 {
            1
        } else {
            0
        };
    }
    let mut sum = (sum << 8) / nb_bands;
    sum = (sum + *average) >> 1;
    *average = sum;
    sum = (3 * sum + (((3 - last_decision) << 7) + 64) + 2) >> 2;
    if sum < 80 {
        3
    } else if sum < 256 {
        2
    } else if sum < 384 {
        1
    } else {
        0
    }
}
