//! CELT-only Opus encoder, byte-identical with plain-C float libopus
//! (`OPUS_APPLICATION_RESTRICTED_LOWDELAY`, see docs/ENCODER_PLAN.md).
//!
//! Mono and stereo, all complexities, CBR/VBR/CVBR, 2.5-20 ms frames; the SILK and hybrid
//! encoder lives in `silk_enc`; the mode and bandwidth decisions live in `opus_layer`.

use crate::analysis::{AnalysisInfo, TonalityAnalysis};
use crate::bands::haar1_slice;
use crate::energy::{coarse_params, coarse_update, finalise_offset, fine_offset};
use crate::mathops::{celt_sqrt, floor_i32, max32};
use crate::mdct::mdct_forward;
use crate::modes::{PREEMPH, WINDOW};
use crate::tables::{COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD, EBANDS, EMEANS, NB_EBANDS, OVERLAP};

/// `celt_log2` of the plain float build: `(float)(1.4426950408889634*log(x))`.
#[inline]
pub fn celt_log2(x: f32) -> f32 {
    (1.442695040888963387f64 * (x as f64).ln()) as f32
}

/// Debug dump of intermediate values in the format of the instrumented
/// libopus (`OPUS_DBG`): one `tag: hex hex ...` line per value group.
pub struct Dbg {
    on: bool,
}

impl Dbg {
    pub fn from_env() -> Self {
        Dbg { on: std::env::var_os("OXOPUS_DBG").is_some() }
    }
    pub fn f(&self, tag: &str, v: &[f32]) {
        if !self.on {
            return;
        }
        let mut s = String::with_capacity(tag.len() + 2 + v.len() * 9);
        s.push_str(tag);
        s.push(':');
        for x in v {
            s.push_str(&format!(" {:08x}", x.to_bits()));
        }
        eprintln!("{s}");
    }
    pub fn i(&self, tag: &str, v: &[i32]) {
        if !self.on {
            return;
        }
        let mut s = format!("{tag}:");
        for x in v {
            s.push_str(&format!(" {x}"));
        }
        eprintln!("{s}");
    }
    pub fn one(&self, tag: &str, v: i32) {
        if self.on {
            eprintln!("{tag}: {v}");
        }
    }
}

/// `dc_reject` (float build): 3 Hz high-pass on 48 kHz interleaved input,
/// one memory per channel.
pub fn dc_reject(input: &[f32], out: &mut [f32], hp_mem: &mut [f32; 2], ch: usize) {
    let coef: f32 = 6.3f32 * 3.0f32 / 48000.0f32;
    let coef2: f32 = 1.0f32 - coef;
    const VERY_SMALL: f32 = 1e-30;
    if ch == 2 {
        // both channels in lock-step: two independent recurrences, same per-channel order
        let (mut m0, mut m1) = (hp_mem[0], hp_mem[1]);
        for (o, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(input.as_chunks::<2>().0) {
            let [x0, x1] = *x;
            o[0] = x0 - m0;
            o[1] = x1 - m1;
            m0 = coef * x0 + VERY_SMALL + coef2 * m0;
            m1 = coef * x1 + VERY_SMALL + coef2 * m1;
        }
        *hp_mem = [m0, m1];
        return;
    }
    for c in 0..ch {
        let mut m0 = hp_mem[c];
        let mut k = c;
        while k < input.len() {
            let x = input[k];
            out[k] = x - m0;
            m0 = coef * x + VERY_SMALL + coef2 * m0;
            k += ch;
        }
        hp_mem[c] = m0;
    }
}

/// `compute_band_energies` (float build) for one channel, `lm` = log2(M).
pub fn compute_band_energies(x: &[f32], band_e: &mut [f32], end: usize, lm: usize) {
    for i in 0..end {
        let lo = (EBANDS[i] as usize) << lm;
        let hi = (EBANDS[i + 1] as usize) << lm;
        let xy = crate::mathops::celt_inner_prod(&x[lo..hi], &x[lo..hi]);
        band_e[i] = celt_sqrt(1e-27f32 + xy);
    }
}

/// `amp2Log2` (float build) for one channel.
pub fn amp2_log2(eff_end: usize, end: usize, band_e: &[f32], band_log_e: &mut [f32]) {
    for i in 0..eff_end {
        band_log_e[i] = celt_log2(band_e[i]) - EMEANS[i];
    }
    for v in &mut band_log_e[eff_end..end] {
        *v = -14.0;
    }
}

/// `normalise_bands` (float build) for one channel.
pub fn normalise_bands(freq: &[f32], x: &mut [f32], band_e: &[f32], end: usize, lm: usize) {
    for i in 0..end {
        let g = 1.0f32 / (1e-27f32 + band_e[i]);
        for j in (EBANDS[i] as usize) << lm..(EBANDS[i + 1] as usize) << lm {
            x[j] = freq[j] * g;
        }
    }
}

/// Front-end output of one frame; channels back to back.
pub struct Analysis {
    pub freq: Vec<f32>,
    pub band_e: [f32; 2 * NB_EBANDS],
    pub band_log_e: [f32; 2 * NB_EBANDS],
    pub x: Vec<f32>,
}

/// Result of the time-domain stage (pre-emphasis, tone, transient).
pub struct Prepared {
    /// One buffer of `OVERLAP + n` samples per channel.
    pub inb: Vec<Vec<f32>>,
    pub silence: bool,
    pub is_transient: bool,
    pub tf_estimate: f32,
    pub tf_chan: usize,
    pub tone_freq: f32,
    pub toneishness: f32,
    /// hybrid only: a transient too weak to code with short blocks
    pub weak_transient: bool,
}

/// Second half of `tone_lpc`: from the correlation sums `r00`, `r01`, `r02` over
/// `x[..len - 2 * delay]` to the two predictor coefficients (None on failure).
fn tone_lpc_finish(x: &[f32], delay: usize, r00: f32, r01: f32, r02: f32) -> Option<[f32; 2]> {
    let len = x.len();
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += x[len + i - 2 * delay] * x[len + i - 2 * delay] - x[i] * x[i];
    }
    let r11 = r00 + edges;
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += x[len + i - delay] * x[len + i - delay] - x[i + delay] * x[i + delay];
    }
    let r22 = r11 + edges;
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += x[len + i - 2 * delay] * x[len + i - delay] - x[i] * x[i + delay];
    }
    let r12 = r01 + edges;
    let (r00n, r01n, r11n, r02n, r12n) = (r00 + r22, r01 + r12, 2.0f32 * r11, 2.0f32 * r02, r12 + r01);
    let (r00, r01, r11, r02, r12) = (r00n, r01n, r11n, r02n, r12n);
    let den = r00 * r11 - r01 * r01;
    if den < 0.001f32 * (r00 * r11) {
        return None;
    }
    let num1 = r02 * r11 - r01 * r12;
    let l1 = if num1 >= den {
        1.0f32
    } else if num1 <= -den {
        -1.0f32
    } else {
        num1 / den
    };
    let num0 = r00 * r12 - r02 * r01;
    let l0 = if 0.5f32 * num0 >= den {
        1.999999f32
    } else if 0.5f32 * num0 <= -den {
        -1.999999f32
    } else {
        num0 / den
    };
    Some([l0, l1])
}

/// `tone_lpc` (float build). Returns None on failure.
#[cfg(test)]
fn tone_lpc(x: &[f32], delay: usize) -> Option<[f32; 2]> {
    let len = x.len();
    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..len - 2 * delay {
        r00 += x[i] * x[i];
        r01 += x[i] * x[i + delay];
        r02 += x[i] * x[i + 2 * delay];
    }
    tone_lpc_finish(x, delay, r00, r01, r02)
}

/// Delays `tone_detect` tries after the first: 2, 4, 8, 16, 32.
const TONE_DELAYS: [usize; 5] = [2, 4, 8, 16, 32];

/// `tone_lpc` for all of `TONE_DELAYS` in one pass over `x`. Every sum still adds its terms in
/// the scalar order, so the results are bit-identical, but the dependent float additions of
/// the different delays (and of the shared `r00`, whose partial sums are the `r00` of the
/// shorter ranges) overlap instead of running one call after the other.
fn tone_sums_multi(x: &[f32]) -> [(f32, f32, f32); 5] {
    let len = x.len();
    // range ends, descending in delay: len - 2 * delay
    let mut r00 = 0.0f32;
    let mut r01 = [0.0f32; 5];
    let mut r02 = [0.0f32; 5];
    let mut out = [(0.0f32, 0.0f32, 0.0f32); 5];
    let mut start = 0usize;
    // k = number of delays still running: 5, 4, ..., 1 (delay index k-1 ends first)
    for k in (1..=5).rev() {
        let end = len - 2 * TONE_DELAYS[k - 1];
        match k {
            5 => tone_seg::<5>(x, start, end, &mut r00, &mut r01, &mut r02),
            4 => tone_seg::<4>(x, start, end, &mut r00, &mut r01, &mut r02),
            3 => tone_seg::<3>(x, start, end, &mut r00, &mut r01, &mut r02),
            2 => tone_seg::<2>(x, start, end, &mut r00, &mut r01, &mut r02),
            _ => tone_seg::<1>(x, start, end, &mut r00, &mut r01, &mut r02),
        }
        out[k - 1] = (r00, r01[k - 1], r02[k - 1]);
        start = end;
    }
    out
}

#[inline(always)]
fn tone_seg<const N: usize>(
    x: &[f32],
    start: usize,
    end: usize,
    r00: &mut f32,
    r01: &mut [f32; 5],
    r02: &mut [f32; 5],
) {
    let (mut a, mut b, mut c) = (*r00, [0.0f32; N], [0.0f32; N]);
    b.copy_from_slice(&r01[..N]);
    c.copy_from_slice(&r02[..N]);
    for i in start..end {
        let xi = x[i];
        a += xi * xi;
        for k in 0..N {
            let d = TONE_DELAYS[k];
            b[k] += xi * x[i + d];
            c[k] += xi * x[i + 2 * d];
        }
    }
    *r00 = a;
    r01[..N].copy_from_slice(&b);
    r02[..N].copy_from_slice(&c);
}

/// All of `tone_lpc`'s correlation sums for delays 1, 2, 4, ..., 32 from eight
/// running sums `acc[off] += x[i] * x[i + off]`, `off` in {0, 1, 2, 4, 8, 16, 32,
/// 64}, one AVX2 lane each. `r00`, `r01` and `r02` of delay `d` sum `x[i]*x[i]`,
/// `x[i]*x[i+d]` and `x[i]*x[i+2d]` for `i < len - 2d`, in index order: that is
/// lane `0`, `d` and `2d` read when `i` reaches `len - 2d`. Each lane adds the
/// same products in the same order as the scalar loops (separate mul and add),
/// so every sum is bit-identical; `r02` of delay `d` and `r01` of delay `2d`
/// even share one lane. Returns `[(r00, r01, r02)]` for delays 1..32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tone_sums_avx2(x: &[f32]) -> [(f32, f32, f32); 6] {
    use std::arch::x86_64::*;
    let len = x.len();
    debug_assert!(len > 64 + 2 && len <= 2048);
    // zero padding past len: a lane is read only up to its last needed end
    let mut xp = [0.0f32; 2048 + 64];
    xp[..len].copy_from_slice(x);
    let idx = _mm256_setr_epi32(0, 1, 2, 4, 8, 16, 32, 64);
    let base = xp.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut snap = [[0.0f32; 8]; 6];
    let mut i = 0usize;
    // ends, ascending: delay 32 first (len - 64), delay 1 last (len - 2)
    for k in (0..6).rev() {
        let end = len - (2 << k);
        while i < end {
            let xi = _mm256_set1_ps(*base.add(i));
            let y = _mm256_i32gather_ps::<4>(base.add(i), idx);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(xi, y));
            i += 1;
        }
        _mm256_storeu_ps(snap[k].as_mut_ptr(), acc);
    }
    // lane of offset 2^j is j + 1; offset 0 is lane 0
    std::array::from_fn(|k| (snap[k][0], snap[k][k + 1], snap[k][k + 2]))
}

/// `tone_detect` (float build, mono). Returns (freq, toneishness).
pub fn tone_detect(inb: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if inb.len() > 66 && inb.len() <= 2048 && crate::cpu::avx2() {
        // SAFETY: AVX2 detected; length checked.
        let sums = unsafe { tone_sums_avx2(inb) };
        let (a, b, c) = sums[0];
        let mut r = tone_lpc_finish(inb, 1, a, b, c);
        let mut delay = 1usize;
        while delay <= 16 {
            let again = match r {
                None => true,
                Some(l) => l[0] > 1.0f32 && l[1] < 0.0,
            };
            if !again {
                break;
            }
            delay *= 2;
            let (a, b, c) = sums[delay.trailing_zeros() as usize];
            r = tone_lpc_finish(inb, delay, a, b, c);
        }
        return tone_freq(r, delay);
    }
    let mut delay = 1usize;
    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..inb.len() - 2 {
        r00 += inb[i] * inb[i];
        r01 += inb[i] * inb[i + 1];
        r02 += inb[i] * inb[i + 2];
    }
    let mut r = tone_lpc_finish(inb, 1, r00, r01, r02);
    let mut multi = None;
    while delay <= 16 {
        let again = match r {
            None => true,
            Some(l) => l[0] > 1.0f32 && l[1] < 0.0,
        };
        if !again {
            break;
        }
        delay *= 2;
        let sums = multi.get_or_insert_with(|| tone_sums_multi(inb));
        let (a, b, c) = sums[delay.trailing_zeros() as usize - 1];
        r = tone_lpc_finish(inb, delay, a, b, c);
    }
    tone_freq(r, delay)
}

fn tone_freq(r: Option<[f32; 2]>, delay: usize) -> (f32, f32) {
    if let Some(l) = r {
        let t = (l[0] * l[0]) as f64 + 3.999999f64 * l[1] as f64;
        if t < 0.0 {
            let freq = ((0.5f32 * l[0]) as f64).acos() / delay as f64;
            return (freq as f32, -l[1]);
        }
    }
    (-1.0, 0.0)
}

/// Per-channel part of `transient_analysis`: the (non-negative) `unmask`
/// metric, for `C` channels in lock-step. Each channel keeps exactly the
/// scalar operation order; running the channels (and the high-pass and energy
/// stages) side by side only gives the CPU independent recurrences to overlap.
fn transient_unmask<const C: usize>(chs: [&[f32]; C], forward_decay: f32) -> [i32; C] {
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
    if crate::stock_x86::fast() && len2 >= 16 {
        let mut out = [0i32; C];
        for c in 0..C {
            let (mean, max_e) = transient_energy_fast(&chs[c][..2 * len2], forward_decay, &mut tmp[c][..len2]);
            out[c] = unmask_metric(&tmp[c][..len2], mean, max_e, &INV_TABLE);
        }
        return out;
    }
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
                mem0[c] = mem0[c] - x + 0.5f32 * mem1[c];
                mem1[c] = x - mem00;
            }
            if 2 * i < 12 {
                y = [0.0, 0.0];
            }
            let x2 = y[0] * y[0] + y[1] * y[1];
            mean[c] += x2;
            memf[c] = x2 + (1.0f32 - forward_decay) * memf[c];
            tmp[c][i] = forward_decay * memf[c];
        }
    }
    let mut memb = [0.0f32; C];
    let mut max_e = [0.0f32; C];
    for i in (0..len2).rev() {
        for c in 0..C {
            memb[c] = tmp[c][i] + 0.875f32 * memb[c];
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

/// aarch64 fast mode: same steps as the x86 `transient_energy_fast_impl`, NEON scans.
#[cfg(target_arch = "aarch64")]
fn transient_energy_fast(x: &[f32], forward_decay: f32, tmp: &mut [f32]) -> (f32, f32) {
    use crate::fast_neon::{lin_rec2, max_pos, pair_energy, rev_scale};
    crate::fast_neon::with_scratch(|sc| {
        let (u, rest) = sc.split_at_mut(1088);
        let (s, rest) = rest.split_at_mut(1088);
        let (e, rest) = rest.split_at_mut(544);
        let f = &mut rest[..544];
        let n = x.len();
        let len2 = n / 2;
        u[0] = -x[0];
        for k in 1..n {
            u[k] = 0.5f32 * x[k - 1] - x[k];
        }
        lin_rec2(1.0, -0.5, &u[..n], &mut s[..n], (0.0, 0.0));
        u[0] = x[0];
        for k in 1..n {
            u[k] = s[k - 1] + x[k];
        }
        pair_energy(&u[..2 * len2], &mut e[..len2]);
        e[..6.min(len2)].fill(0.0);
        let mean = sum8(&e[..len2]);
        lin_rec2(1.0f32 - forward_decay, 0.0, &e[..len2], &mut f[..len2], (0.0, 0.0));
        rev_scale(&f[..len2], &mut e[..len2], forward_decay);
        lin_rec2(0.875, 0.0, &e[..len2], &mut f[..len2], (0.0, 0.0));
        rev_scale(&f[..len2], &mut tmp[..len2], 0.125);
        (mean, max_pos(&tmp[..len2]))
    })
}

/// Fast mode: the transient high-pass, pair energies and the forward / backward masking
/// recursions of `transient_unmask` for one channel as blocked scans. Writes the masked
/// energy to `tmp`, returns (mean, max_e).
#[cfg(target_arch = "x86_64")]
fn transient_energy_fast(x: &[f32], forward_decay: f32, tmp: &mut [f32]) -> (f32, f32) {
    crate::fft_avx2::with_scratch(|sc| {
        let (u, rest) = sc.split_at_mut(1088);
        let (s, rest) = rest.split_at_mut(1088);
        let (e, rest) = rest.split_at_mut(544);
        // SAFETY: fast mode implies AVX2+FMA.
        unsafe { transient_energy_fast_impl(x, forward_decay, tmp, u, s, e, &mut rest[..544]) }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn transient_energy_fast_impl(
    x: &[f32],
    forward_decay: f32,
    tmp: &mut [f32],
    u: &mut [f32],
    s: &mut [f32],
    e: &mut [f32],
    f: &mut [f32],
) -> (f32, f32) {
    use crate::fft_avx2::{lin_rec2, max_pos, pair_energy, rev_scale};
    let n = x.len();
    let len2 = n / 2;
    // m0[k+1] = m0[k] - 0.5 m0[k-1] + 0.5 x[k-1] - x[k]; y[k] = m0[k] + x[k] (m0[0] = 0)
    u[0] = -x[0];
    for k in 1..n {
        u[k] = 0.5f32 * x[k - 1] - x[k];
    }
    unsafe { lin_rec2(1.0, -0.5, &u[..n], &mut s[..n], (0.0, 0.0)) };
    // y into u: y[0] = x[0], y[k] = s[k-1] + x[k]
    u[0] = x[0];
    for k in 1..n {
        u[k] = s[k - 1] + x[k];
    }
    unsafe { pair_energy(&u[..2 * len2], &mut e[..len2]) };
    e[..6.min(len2)].fill(0.0);
    let mean = sum8(&e[..len2]);
    unsafe { lin_rec2(1.0f32 - forward_decay, 0.0, &e[..len2], &mut f[..len2], (0.0, 0.0)) };
    // backward: memb[i] = fd * f[i] + 0.875 memb[i+1], on the reversed sequence
    unsafe { rev_scale(&f[..len2], &mut e[..len2], forward_decay) };
    unsafe { lin_rec2(0.875, 0.0, &e[..len2], &mut f[..len2], (0.0, 0.0)) };
    unsafe { rev_scale(&f[..len2], &mut tmp[..len2], 0.125) };
    let max_e = unsafe { max_pos(&tmp[..len2]) };
    (mean, max_e)
}

/// `transient_analysis` (float build). Returns (is_transient, tf_estimate,
/// tf_chan, weak_transient); weak transients only exist in hybrid mode.
pub fn transient_analysis(
    chs: &[Vec<f32>],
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

/// CELT front end (one or two channels).
pub struct Frontend {
    ch: usize,
    preemph_mem: [f32; 2],
    in_mem: [[f32; OVERLAP]; 2],
    prefilter_mem: [Vec<f32>; 2],
    overlap_max: f32,
}

impl Default for Frontend {
    fn default() -> Self {
        Self::new(1)
    }
}

impl Frontend {
    pub fn new(ch: usize) -> Self {
        Frontend {
            ch,
            preemph_mem: [0.0; 2],
            in_mem: [[0.0; OVERLAP]; 2],
            prefilter_mem: [vec![0.0; COMBFILTER_MAXPERIOD], vec![0.0; COMBFILTER_MAXPERIOD]],
            overlap_max: 0.0,
        }
    }

    /// Time-domain stage. `pcm` is the dc-rejected interleaved frame.
    pub fn prepare(
        &mut self,
        pcm: &[f32],
        complexity: i32,
        lsb_depth: i32,
        stream_ch: usize,
        allow_weak: bool,
        dbg: &Dbg,
    ) -> Prepared {
        let ch = self.ch;
        let n = pcm.len() / ch;
        // MAX/MIN as libopus writes them (`a > b ? a : b`): a NaN input propagates.
        let maxabs = crate::mathops::maxabs_seq;
        // libopus measures `C` (stream channels) * N samples of the interleaved input
        let c = stream_ch;
        let sample_max = maxabs(&pcm[..c * (n - OVERLAP)]);
        let sample_max = if self.overlap_max > sample_max { self.overlap_max } else { sample_max };
        self.overlap_max = maxabs(&pcm[c * (n - OVERLAP)..c * n]);
        let sample_max = if sample_max > self.overlap_max { sample_max } else { self.overlap_max };
        // `need_clip` of celt_encode_with_ec: in the float build the threshold is
        // compared against the unscaled input, so it only triggers for |x| > 65536.
        let need_clip = sample_max > 65536.0f32;
        let silence = sample_max <= 1.0f32 / (1u32 << lsb_depth) as f32;

        let mut pre: Vec<Vec<f32>> = Vec::with_capacity(ch);
        for c in 0..ch {
            let mut p = Vec::with_capacity(n + OVERLAP);
            p.extend_from_slice(&self.prefilter_mem[c][COMBFILTER_MAXPERIOD - OVERLAP..]);
            let mm = self.preemph_mem[c];
            p.extend((0..n).map(|i| {
                let mut x = pcm[ch * i + c] * 32768.0f32;
                if need_clip {
                    // MAX32(-65536, MIN32(65536, x)) with libopus' NaN behaviour
                    let t = if 65536.0f32 < x { 65536.0f32 } else { x };
                    x = if -65536.0f32 > t { -65536.0f32 } else { t };
                }
                x
            }));
            // inp[i] = x[i] - m, m = coef * x[i - 1]: no recurrence, so do it in place from
            // the end (x[i - 1] is still unmodified) and let it vectorise
            let xs = &mut p[OVERLAP..];
            let next_mm = PREEMPH * xs[n - 1];
            for i in (1..n).rev() {
                xs[i] -= PREEMPH * xs[i - 1];
            }
            xs[0] -= mm;
            self.preemph_mem[c] = next_mm;
            pre.push(p);
        }
        let (tone_freq, mut toneishness) = if ch == 2 {
            let sum: Vec<f32> = pre[0].iter().zip(&pre[1]).map(|(a, b)| a + b).collect();
            tone_detect(&sum)
        } else {
            tone_detect(&pre[0])
        };
        let (mut is_transient, mut tf_estimate, mut tf_chan, mut weak_transient) = (false, 0.0f32, 0usize, false);
        if complexity >= 1 {
            let (t, e, c, w) = transient_analysis(&pre, tone_freq, toneishness, allow_weak);
            is_transient = t;
            tf_estimate = e;
            tf_chan = c;
            weak_transient = w;
        }
        let lim = 1.0f32 - tf_estimate;
        toneishness = if toneishness < lim { toneishness } else { lim };
        dbg.f("tone", &[tone_freq]);
        dbg.f("toneish", &[toneishness]);
        if dbg.on {
            let all: Vec<f32> = pre.iter().flatten().copied().collect();
            dbg.f("in", &all);
        }
        Prepared { inb: pre, silence, is_transient, tf_estimate, tf_chan, tone_freq, toneishness, weak_transient }
    }

    /// `run_prefilter` (tone branch and no-pitch branch; the complexity >= 5
    /// pitch search is not ported). Converts `prep.inb` into the filtered MDCT
    /// input and updates the history.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefilter(
        &mut self,
        prep: &mut Prepared,
        enabled: bool,
        complexity: i32,
        nb_available_bytes: i32,
        st: &mut PfState,
        prefilter_tapset: usize,
        max_pitch_ratio: Option<f32>,
    ) -> PfResult {
        let ch = self.ch;
        let n = prep.inb[0].len() - OVERLAP;
        let max_period = COMBFILTER_MAXPERIOD;
        let mut pre: Vec<Vec<f32>> = Vec::with_capacity(ch);
        for c in 0..ch {
            let mut p = Vec::with_capacity(n + max_period);
            p.extend_from_slice(&self.prefilter_mem[c]);
            p.extend_from_slice(&prep.inb[c][OVERLAP..]);
            pre.push(p);
        }
        let (pitch_index, mut gain1): (i32, f32);
        if enabled && prep.toneishness > 0.99f32 {
            let mut tone_freq = prep.tone_freq;
            let mut multiple = 1i32;
            if tone_freq >= 3.1416f32 {
                tone_freq = 3.141593f32 - tone_freq;
            }
            while tone_freq >= multiple as f32 * 0.39f32 {
                multiple += 1;
            }
            if tone_freq > 0.006148f32 {
                let v = (0.5f64 + 2.0f32 as f64 * std::f64::consts::PI * multiple as f64 / tone_freq as f64).floor();
                pitch_index = (v as i32).min(max_period as i32 - 2);
            } else {
                pitch_index = 15;
            }
            gain1 = 0.75f32;
        } else if enabled && complexity >= 5 {
            let min_period = COMBFILTER_MINPERIOD as i32;
            let mp = max_period as i32;
            let half = (max_period + n) >> 1;
            let mut pitch_buf = vec![0.0f32; half];
            {
                let chs: Vec<&[f32]> = pre.iter().map(|v| &v[..]).collect();
                crate::pitch::pitch_downsample(&chs, &mut pitch_buf, half);
            }
            let mut pi = crate::pitch::pitch_search(
                &pitch_buf[(max_period >> 1)..],
                &pitch_buf,
                n,
                (mp - 3 * min_period) as usize,
            );
            pi = mp - pi;
            let mut g =
                crate::pitch::remove_doubling(&pitch_buf, mp, min_period, n as i32, &mut pi, st.period, st.gain);
            if pi > mp - 2 {
                pi = mp - 2;
            }
            g *= 0.7f32;
            pitch_index = pi;
            gain1 = g;
        } else {
            gain1 = 0.0;
            pitch_index = 15;
        }
        if let Some(r) = max_pitch_ratio {
            gain1 *= r;
        }
        let mut pf_threshold = 0.2f32;
        if (pitch_index - st.period).abs() * 10 > pitch_index {
            pf_threshold += 0.2f32;
            if prep.tf_estimate > 0.98f32 {
                gain1 = 0.0;
            }
        }
        if nb_available_bytes < 25 {
            pf_threshold += 0.1f32;
        }
        if nb_available_bytes < 35 {
            pf_threshold += 0.1f32;
        }
        if st.gain > 0.4f32 {
            pf_threshold -= 0.1f32;
        }
        if st.gain > 0.55f32 {
            pf_threshold -= 0.1f32;
        }
        pf_threshold = max32(pf_threshold, 0.2f32);
        let (mut pf_on, mut qg);
        if gain1 < pf_threshold {
            gain1 = 0.0;
            pf_on = false;
            qg = 0;
        } else {
            if (gain1 - st.gain).abs() < 0.1f32 {
                gain1 = st.gain;
            }
            qg = ((0.5f32 + gain1 * 32.0f32 / 3.0f32) as f64).floor() as i32 - 1;
            qg = qg.clamp(0, 7);
            gain1 = 0.09375f32 * (qg + 1) as f32;
            pf_on = true;
        }
        st.period = st.period.max(15);
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(ch);
        for c in 0..ch {
            let mut inb = vec![0.0f32; n + OVERLAP];
            inb[..OVERLAP].copy_from_slice(&self.in_mem[c]);
            // shortMdctSize - overlap == 0: only the overlap part is filtered.
            comb_filter_oop(
                &mut inb[OVERLAP..],
                &pre[c],
                max_period,
                st.period,
                pitch_index,
                n,
                -st.gain,
                -gain1,
                st.tapset,
                prefilter_tapset,
            );
            outs.push(inb);
        }
        // `before[c]` / `after[c]`: four independent sequential |x| sums, run side by side
        let (before, after) = abs_sums(&pre, &outs, max_period, n, ch);
        let cancel_pitch = if ch == 2 {
            let g = 0.25f32 * gain1;
            let thresh0 = g * before[0] + 0.01f32 * before[1];
            let thresh1 = g * before[1] + 0.01f32 * before[0];
            let mut cancel = false;
            if after[0] - before[0] > thresh0 || after[1] - before[1] > thresh1 {
                cancel = true;
            }
            if before[0] - after[0] < thresh0 && before[1] - after[1] < thresh1 {
                cancel = true;
            }
            cancel
        } else {
            after[0] > before[0]
        };
        if cancel_pitch {
            for c in 0..ch {
                let inb = &mut outs[c];
                inb[OVERLAP..].copy_from_slice(&pre[c][max_period..]);
                comb_filter_oop(
                    &mut inb[OVERLAP..],
                    &pre[c],
                    max_period,
                    st.period,
                    pitch_index,
                    OVERLAP,
                    -st.gain,
                    -0.0,
                    st.tapset,
                    prefilter_tapset,
                );
            }
            gain1 = 0.0;
            pf_on = false;
            qg = 0;
        }
        for c in 0..ch {
            self.in_mem[c].copy_from_slice(&outs[c][n..n + OVERLAP]);
            // prefilter_mem <- last max_period samples of [mem, frame]
            self.prefilter_mem[c].copy_from_slice(&pre[c][n..n + max_period]);
        }
        prep.inb = outs;
        PfResult { pf_on, pitch_index, gain1, qg }
    }

    /// Frequency-domain stage for `lm` and short/long blocks.
    pub fn transform(&self, inb: &[Vec<f32>], lm: usize, short: bool, end: usize, stream_ch: usize) -> Analysis {
        let ch = self.ch;
        let n = inb[0].len() - OVERLAP;
        let m = 1usize << lm;
        let mut freq = vec![0.0f32; ch * n];
        let mut band_e = [0.0f32; 2 * NB_EBANDS];
        let mut band_log_e = [0.0f32; 2 * NB_EBANDS];
        let mut x = vec![0.0f32; ch * n];
        for c in 0..ch {
            let f = &mut freq[c * n..(c + 1) * n];
            if short {
                for b in 0..m {
                    mdct_forward(&inb[c][b * 120..], &mut f[b..], 3, m);
                }
            } else {
                mdct_forward(&inb[c], f, 3 - lm, 1);
            }
        }
        if ch == 2 && stream_ch == 1 {
            // compute_mdcts: the mono stream codes the average of both channels
            for i in 0..n {
                freq[i] = 0.5f32 * freq[i] + 0.5f32 * freq[n + i];
            }
        }
        for c in 0..stream_ch {
            let f = &freq[c * n..(c + 1) * n];
            compute_band_energies(f, &mut band_e[c * NB_EBANDS..], end, lm);
            amp2_log2(end, end, &band_e[c * NB_EBANDS..], &mut band_log_e[c * NB_EBANDS..]);
            normalise_bands(f, &mut x[c * n..(c + 1) * n], &band_e[c * NB_EBANDS..], end, lm);
        }
        let _ = WINDOW.len();
        Analysis { freq, band_e, band_log_e, x }
    }
}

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

#[inline]
fn ming(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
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
pub fn dynalloc_analysis(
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
    use crate::modes::LOGN;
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
        noise_floor[i] =
            0.0625f32 * (LOGN[i] as f32) + 0.5f32 + ((9 - lsb_depth) as f32) - EMEANS[i] + 0.0062f32 * ii * ii;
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
                f[i] = ming(f[i - 1] + 1.5f32, b3[i]);
            }
            for i in (0..last).rev() {
                f[i] = ming(f[i], ming(f[i + 1] + 2.0f32, b3[i]));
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
            d.importance[i] = floor_i32(0.5f32 + 13.0f32 * crate::mathops::celt_exp2(ming(f[i], 4.0f32)));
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
                f[i] += (1.0f32 / 64.0f32) * lb[i] as f32;
            }
        }
        let mut tot_boost = 0i32;
        for i in start..end {
            f[i] = ming(f[i], 4.0f32);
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

use crate::range_enc::RangeEncoder;
use crate::tables::{PRED_COEF, SMALL_ENERGY_ICDF, SPREAD_ICDF, TF_SELECT_TABLE, TRIM_ICDF};

/// `loss_distortion` (float build), `c` channels back to back.
fn loss_distortion(e_bands: &[f32], old: &[f32], start: usize, end: usize, c: usize) -> f32 {
    let mut dist = 0.0f32;
    for ch in 0..c {
        for i in start..end {
            let d = e_bands[i + ch * NB_EBANDS] - old[i + ch * NB_EBANDS];
            dist += d * d;
        }
    }
    if dist < 200.0 {
        dist
    } else {
        200.0
    }
}

/// `quant_coarse_energy_impl` (float build), no LFE.
#[allow(clippy::too_many_arguments)]
fn quant_coarse_energy_impl(
    c: usize,
    start: usize,
    end: usize,
    e_bands: &[f32],
    old: &mut [f32],
    budget: i32,
    error: &mut [f32],
    enc: &mut RangeEncoder,
    lm: usize,
    intra: bool,
    max_decay: f32,
) -> i32 {
    let mut badness = 0;
    let mut prev = [0.0f32; 2];
    if enc.tell() + 3 <= budget {
        enc.bit_logp(intra, 3);
    }
    let (model, coef, beta) = coarse_params(lm, intra);
    for i in start..end {
        for ch in 0..c {
            let k = i + ch * NB_EBANDS;
            let x = e_bands[k];
            let old_e = max32(-9.0f32, old[k]);
            let f = x - coef * old_e - prev[ch];
            let mut qi = floor_i32(0.5f32 + f);
            let decay_bound = max32(-28.0f32, old[k]) - max_decay;
            if qi < 0 && x < decay_bound {
                qi += (decay_bound - x) as i32;
                if qi > 0 {
                    qi = 0;
                }
            }
            let qi0 = qi;
            let tell = enc.tell();
            let bits_left = budget - tell - 3 * c as i32 * (end - i) as i32;
            if i != start && bits_left < 30 {
                if bits_left < 24 {
                    qi = qi.min(1);
                }
                if bits_left < 16 {
                    qi = qi.max(-1);
                }
            }
            if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                enc.laplace(&mut qi, (model[pi] as u32) << 7, (model[pi + 1] as i32) << 6);
            } else if budget - tell >= 2 {
                qi = qi.clamp(-1, 1);
                enc.icdf(((2 * qi) ^ -((qi < 0) as i32)) as usize, &SMALL_ENERGY_ICDF, 2);
            } else if budget - tell >= 1 {
                qi = qi.min(0);
                enc.bit_logp(-qi != 0, 1);
            } else {
                qi = -1;
            }
            error[k] = f - qi as f32;
            badness += (qi0 - qi).abs();
            let q = qi as f32;
            old[k] = coarse_update(old_e, &mut prev[ch], q, coef, beta);
        }
    }
    badness
}

fn l1_metric(tmp: &[f32], lm: i32, bias: f32) -> f32 {
    let mut l1 = 0.0f32;
    for &v in tmp {
        l1 += v.abs();
    }
    // When in doubt, prefer good freq resolution.
    l1 + (lm as f32 * bias) * l1
}

/// `tf_analysis` (mono, tf_chan = 0). Returns tf_select.
#[allow(clippy::too_many_arguments)]
fn tf_analysis(
    len: usize,
    is_transient: bool,
    tf_res: &mut [i32],
    lambda: i32,
    x: &[f32],
    lm: usize,
    tf_estimate: f32,
    importance: &[i32],
) -> i32 {
    let m1 = -0.25f32;
    let m2 = 0.5f32 - tf_estimate;
    let bias = 0.04f32 * if m1 > m2 { m1 } else { m2 };
    let lmi = lm as i32;
    let it = is_transient as usize;
    let mut metric = [0i32; NB_EBANDS];
    let mut tmp = [0.0f32; 176];
    let mut tmp_1 = [0.0f32; 176];
    for i in 0..len {
        let bw = (EBANDS[i + 1] - EBANDS[i]) as usize;
        let n = bw << lm;
        let narrow = bw == 1;
        tmp[..n].copy_from_slice(&x[(EBANDS[i] as usize) << lm..][..n]);
        let mut l1 = l1_metric(&tmp[..n], if is_transient { lmi } else { 0 }, bias);
        let mut best_l1 = l1;
        let mut best_level = 0i32;
        if is_transient && !narrow {
            tmp_1[..n].copy_from_slice(&tmp[..n]);
            haar1_slice(&mut tmp_1[..n], n >> lm, 1 << lm);
            l1 = l1_metric(&tmp_1[..n], lmi + 1, bias);
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = -1;
            }
        }
        let kmax = lmi + (!(is_transient || narrow)) as i32;
        for k in 0..kmax {
            let b = if is_transient { lmi - k - 1 } else { k + 1 };
            haar1_slice(&mut tmp[..n], n >> k, 1 << k);
            l1 = l1_metric(&tmp[..n], b, bias);
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = k + 1;
            }
        }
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
fn spreading_decision(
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

/// Bitrate setting, like `OPUS_SET_BITRATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bitrate {
    /// libopus default: `60 * frame_rate + 48000 * channels` bit/s.
    Auto,
    /// 1.5 Mbit/s, i.e. as many bytes as the output buffer allows.
    Max,
    /// Target in bit/s, clamped to 500..=750000 per channel like libopus.
    Bits(i32),
}

/// Rate control, like `OPUS_SET_VBR` / `OPUS_SET_VBR_CONSTRAINT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateMode {
    /// Hard CBR: every packet has the same size (padded if needed).
    Cbr,
    /// Unconstrained VBR.
    Vbr,
    /// Constrained VBR (libopus default).
    Cvbr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeError {
    InvalidChannels,
    InvalidComplexity,
    InvalidBitrate,
    InvalidLsbDepth,
    /// The PCM slice is empty or not a multiple of the channel count.
    InvalidPcmLength,
    /// Only 2.5, 5, 10 and 20 ms frames are supported.
    InvalidFrameSize,
    /// The output buffer is empty.
    BufferTooSmall,
    /// libopus would code a hybrid (or CELT) frame longer than 20 ms as repacketized 20 ms
    /// frames, which is not ported yet (docs/PLAN.md Phase 8). The encoder state is unspecified afterwards:
    /// call `reset()`.
    Unsupported,
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EncodeError::InvalidChannels => "channels must be 1 or 2",
            EncodeError::InvalidComplexity => "complexity must be 0..=10",
            EncodeError::InvalidBitrate => "bitrate must be positive",
            EncodeError::InvalidLsbDepth => "lsb_depth must be 8..=24",
            EncodeError::InvalidPcmLength => "pcm length is zero or not a multiple of the channel count",
            EncodeError::InvalidFrameSize => "frame size must be 120, 240, 480 or 960 samples per channel",
            EncodeError::BufferTooSmall => "output buffer is empty",
            EncodeError::Unsupported => "libopus would code this frame as SILK or hybrid, which is not supported yet",
        })
    }
}

impl std::error::Error for EncodeError {}

/// `OPUS_APPLICATION_*`. `RestrictedLowDelay` is CELT-only with no look-ahead
/// delay compensation; `Audio` adds the Opus layer's 4 ms delay buffer and,
/// as it is ported (docs/PLAN.md Phase 6), the automatic mode, bandwidth and
/// channel decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Application {
    RestrictedLowDelay,
    Audio,
}

/// Samples of the Opus-layer delay compensation (`Fs/250`) and of its delay buffer (`Fs/100`).
const DELAY_COMP: usize = 192;
const ENCODER_BUFFER: usize = 480;

/// `compute_redundancy_bytes`: size of the 5 ms CELT redundancy frame (0: not worth it).
fn compute_redundancy_bytes(max_data: i32, bitrate: i32, frame_rate: i32, channels: i32) -> i32 {
    let base_bits = 40 * channels + 20;
    let rate = 3 * (bitrate + base_bits * (200 - frame_rate)) / 2;
    let bytes = rate / 1600;
    let available = max_data * 8 - 2 * base_bits;
    let cap = (available * 240 / (240 + 48000 / frame_rate) + base_bits) / 8;
    let bytes = bytes.min(cap);
    if bytes > 4 + 8 * channels {
        bytes.min(257)
    } else {
        0
    }
}

/// Coded audio bandwidth (`OPUS_BANDWIDTH_*`). `Auto` lets the encoder pick it
/// (fullband while the automatic decision is not ported, see docs/PLAN.md
/// Phase 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bandwidth {
    Auto,
    /// 4 kHz (CELT end band 13).
    Narrowband,
    /// 6 kHz; CELT codes it as wideband.
    Mediumband,
    /// 8 kHz (end band 17); also what libopus uses for mediumband in CELT.
    Wideband,
    /// 12 kHz (end band 19).
    SuperWideband,
    /// 20 kHz (end band 21).
    Fullband,
}

impl Bandwidth {
    /// Wider than wideband (`Auto` counts as fullband).
    fn above_wb(self) -> bool {
        matches!(self, Bandwidth::SuperWideband | Bandwidth::Fullband | Bandwidth::Auto)
    }

    /// CELT end band and the bandwidth field of the TOC byte (0..=3).
    fn end_band(self) -> usize {
        match self {
            Bandwidth::Narrowband => 13,
            Bandwidth::Mediumband | Bandwidth::Wideband => 17,
            Bandwidth::SuperWideband => 19,
            Bandwidth::Auto | Bandwidth::Fullband => 21,
        }
    }
}

/// `OPUS_SET_FORCE_MODE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForceMode {
    Celt,
    Silk,
    Hybrid,
}

/// Mode transition of a frame (`redundancy`, `celt_to_silk`, `to_celt` of `opus_encode_native`).
#[derive(Clone, Copy, Default)]
struct Trans {
    /// a 5 ms CELT redundancy frame goes with this frame
    on: bool,
    /// the redundancy frame precedes the SILK/hybrid frame (CELT -> SILK/hybrid)
    celt_to_silk: bool,
    /// this SILK/hybrid frame is the delayed last one before a switch to CELT
    to_celt: bool,
    /// first frame at a new SILK internal rate: the redundancy frame precedes it and the
    /// SILK encoder is primed with `prefill = 2` (its rate control is kept)
    bw_switch: bool,
}

/// `st->mode`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Silk,
    Hybrid,
    Celt,
}

/// Encoder settings; `Default` matches a fresh libopus encoder (stereo, auto
/// bitrate, complexity 9, constrained VBR, 24-bit input).
#[derive(Clone, Copy, Debug)]
pub struct EncoderConfig {
    pub channels: usize,
    pub bitrate: Bitrate,
    pub complexity: i32,
    pub rate_mode: RateMode,
    /// Significant bits of the input (`OPUS_SET_LSB_DEPTH`), 8..=24.
    pub lsb_depth: i32,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        EncoderConfig { channels: 2, bitrate: Bitrate::Auto, complexity: 9, rate_mode: RateMode::Cvbr, lsb_depth: 24 }
    }
}

/// `bits_to_bitrate` / `bitrate_to_bits` of celt.h at 48 kHz.
/// `compute_frame_energy` (float build): mean square of the interleaved frame.
fn frame_energy(pcm: &[f32]) -> f32 {
    crate::mathops::celt_inner_prod(pcm, pcm) / pcm.len() as f32
}

/// `gen_toc`: `framerate` is `Fs / frame_size` (integer division, so 16 for 60 ms).
fn gen_toc(mode: Mode, framerate: i32, bw: Bandwidth, channels: usize) -> u8 {
    let mut fr = framerate;
    let mut period = 0u8;
    while fr < 400 {
        fr <<= 1;
        period += 1;
    }
    let idx = match bw {
        Bandwidth::Narrowband => 0u8,
        Bandwidth::Mediumband => 1,
        Bandwidth::Wideband => 2,
        Bandwidth::SuperWideband => 3,
        Bandwidth::Auto | Bandwidth::Fullband => 4,
    };
    let toc = match mode {
        Mode::Silk => idx << 5 | (period - 2) << 3,
        Mode::Celt => 0x80 | idx.saturating_sub(1) << 5 | period << 3,
        Mode::Hybrid => 0x60 | (idx - 3) << 4 | (period - 2) << 3,
    };
    toc | ((channels == 2) as u8) << 2
}

fn bits_to_bitrate(bits: i32, frame: i32) -> i32 {
    bits * (6 * 48000 / frame) / 6
}
fn bitrate_to_bits(bitrate: i32, frame: i32) -> i32 {
    bitrate * 6 / (6 * 48000 / frame)
}

/// Persistent CELT encoder state (mono or stereo), the equivalent of a libopus
/// `OpusEncoder` created with `OPUS_APPLICATION_RESTRICTED_LOWDELAY`, fullband
/// (CELT-only, no look-ahead delay compensation, no FEC/DTX).
pub struct OpusEncoder {
    ch: usize,
    /// Channels coded in the stream (`st->stream_channels`): 1 or `ch`.
    stream_ch: usize,
    /// `st->prev_channels`: stream channels of the previous frame.
    prev_channels: usize,
    /// `OPUS_SET_FORCE_CHANNELS` (stereo input only; `None` = auto, which is stereo until the automatic decision is ported).
    force_ch: Option<usize>,
    /// `OPUS_SET_FORCE_MODE`: skips the automatic CELT/SILK/hybrid decision.
    force_mode: Option<ForceMode>,
    /// Float kernel set (see `set_stock_x86_kernels`, `set_fast`).
    kernels: crate::stock_x86::KernelMode,
    /// `st->prev_mode`: the mode the next frame transitions from (CELT after a
    /// delayed switch to CELT, whatever was coded); meaningless while `first`.
    prev_mode: Mode,
    /// CELT `force_intra` / `disable_pf` (`CELT_SET_PREDICTION(0)`: the frame after a
    /// mode switch is coded without inter-frame prediction).
    force_intra: bool,
    disable_pf: bool,
    /// SILK encoder state, created on the first SILK frame.
    silk: Option<Box<crate::silk_enc::enc_api::SilkEncoder>>,
    /// `st->silk_mode`.
    silk_ctl: crate::silk_enc::control::EncControl,
    /// `st->peak_signal_energy` (only tracked when SILK can be selected).
    peak_energy: f32,
    hp_mem: [f32; 2],
    fe: Frontend,
    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],
    energy_error: [f32; 2 * NB_EBANDS],
    delayed_intra: f32,
    spread_decision: i32,
    tonal_average: i32,
    hf_average: i32,
    tapset_decision: i32,
    intensity: i32,
    stereo_saving: f32,
    /// `hybrid_stereo_width_Q14` of the Opus layer (stereo width reduction).
    width_q14: i32,
    last_coded_bands: usize,
    consec_transient: i32,
    /// `st->rng`: final range coder state of the previous frame; seeds the
    /// folding noise of the resynthesising (complexity >= 8 stereo) band coder.
    rng: u32,
    pf: PfState,
    /// `None` = CBR, `Some(constrained)` = VBR / CVBR.
    vbr: Option<bool>,
    analysis: TonalityAnalysis,
    cur_analysis: AnalysisInfo,
    /// What the CELT encoder holds of it (`CELT_SET_ANALYSIS`, cleared by `OPUS_RESET_STATE`).
    celt_ai: AnalysisInfo,
    /// `CELT_SET_SILK_INFO`: SILK `signalType` / quantisation offset of the hybrid frame.
    celt_silk: (i32, i32),
    spec_avg: f32,
    vbr_reservoir: i32,
    vbr_drift: i32,
    vbr_offset: i32,
    vbr_count: i32,
    complexity: i32,
    bitrate: Bitrate,
    lsb_depth: i32,
    application: Application,
    /// `st->delay_buffer`: the last `ENCODER_BUFFER` input samples (after DC rejection), interleaved.
    delay_buf: Vec<f32>,
    /// `ec_tell` of the range coder after the last CELT frame
    last_tell: i32,
    /// `prev_HB_gain`: gain applied to the CELT part of the previous frame (hybrid)
    prev_hb_gain: f32,
    bandwidth: Bandwidth,
    /// `st->bandwidth` after the last full frame (never `Auto`).
    last_bw: Bandwidth,
    /// `st->bandwidth`: persists between frames (SILK only re-decides when it may switch).
    st_bw: Bandwidth,
    /// `silk_bw_switch`: the previous SILK frame was the last at its internal rate.
    silk_bw_switch: bool,
    /// Bandwidth coded in the frame being encoded.
    cur_bw: Bandwidth,
    /// `st->auto_bandwidth`.
    auto_bw: Bandwidth,
    /// `st->first`: no frame coded yet.
    first: bool,
    /// `st->voice_ratio` (-1 unknown) and `st->detected_bandwidth`.
    voice_ratio: i32,
    detected_bw: Option<Bandwidth>,
    width_mem: crate::opus_layer::StereoWidth,
    /// `st->mode`: the mode of the last full frame (libopus starts in
    /// MODE_HYBRID), which gives the TOC of the "too little space" frames.
    mode: Mode,
    final_range: u32,
    dbg: Dbg,
}

impl OpusEncoder {
    /// Creates an encoder; fails if a setting is out of range.
    pub fn new(cfg: EncoderConfig) -> Result<Self, EncodeError> {
        if cfg.channels != 1 && cfg.channels != 2 {
            return Err(EncodeError::InvalidChannels);
        }
        let mut e = Self::build(cfg.channels);
        e.set_complexity(cfg.complexity)?;
        e.set_bitrate(cfg.bitrate)?;
        e.set_rate_mode(cfg.rate_mode);
        e.set_lsb_depth(cfg.lsb_depth)?;
        Ok(e)
    }

    pub fn set_complexity(&mut self, complexity: i32) -> Result<(), EncodeError> {
        if !(0..=10).contains(&complexity) {
            return Err(EncodeError::InvalidComplexity);
        }
        self.complexity = complexity;
        Ok(())
    }

    pub fn set_bitrate(&mut self, bitrate: Bitrate) -> Result<(), EncodeError> {
        self.bitrate = match bitrate {
            Bitrate::Bits(b) if b <= 0 => return Err(EncodeError::InvalidBitrate),
            Bitrate::Bits(b) => Bitrate::Bits(b.clamp(500, 750_000 * self.ch as i32)),
            other => other,
        };
        Ok(())
    }

    pub fn set_rate_mode(&mut self, mode: RateMode) {
        self.vbr = match mode {
            RateMode::Cbr => None,
            RateMode::Vbr => Some(false),
            RateMode::Cvbr => Some(true),
        };
    }

    /// Selects the application; call it before the first frame (libopus refuses a change later).
    pub fn set_application(&mut self, application: Application) {
        self.application = application;
    }

    /// Forces the number of coded channels of a stereo input (`OPUS_SET_FORCE_CHANNELS`):
    /// `Some(1)` codes the downmix as mono.
    pub fn set_force_channels(&mut self, channels: Option<usize>) -> Result<(), EncodeError> {
        match channels {
            Some(c) if c < 1 || c > self.ch => return Err(EncodeError::InvalidChannels),
            _ => {}
        }
        self.force_ch = channels;
        Ok(())
    }

    /// Forces CELT-only coding (`OPUS_SET_FORCE_MODE`), whatever the signal and rate.
    pub fn set_force_celt(&mut self, on: bool) {
        self.force_mode = on.then_some(ForceMode::Celt);
    }

    /// `OPUS_SET_FORCE_MODE`; `None` restores the automatic decision.
    /// Forced SILK-only/hybrid needs an explicit bandwidth and may switch to and from CELT
    /// between frames; SILK bandwidth switches, hybrid 40/60 ms and the automatic
    /// SILK/hybrid decision return [`EncodeError::Unsupported`].
    pub fn set_force_mode(&mut self, mode: Option<ForceMode>) {
        self.force_mode = mode;
    }

    /// Forces the coded bandwidth (`OPUS_SET_BANDWIDTH`); `Auto` for now means fullband.
    pub fn set_bandwidth(&mut self, bandwidth: Bandwidth) {
        self.bandwidth = bandwidth;
    }

    /// The bandwidth coded in this frame: the forced one, else fullband.
    fn bandwidth_now(&self) -> Bandwidth {
        match self.bandwidth {
            Bandwidth::Auto => Bandwidth::Fullband,
            b => b,
        }
    }

    pub fn set_lsb_depth(&mut self, depth: i32) -> Result<(), EncodeError> {
        if !(8..=24).contains(&depth) {
            return Err(EncodeError::InvalidLsbDepth);
        }
        self.lsb_depth = depth;
        Ok(())
    }

    /// Prints the symbol/value trace of every stage to stderr in the format of
    /// the instrumented libopus (see `tools/trace_cmp.py`). Off by default.
    pub fn set_trace(&mut self, on: bool) {
        self.dbg.on = on;
    }

    /// Clears the coding state (like `OPUS_RESET_STATE`), keeping the settings.
    pub fn reset(&mut self) {
        let (bitrate, complexity, vbr, lsb, trace, bw, fc, app, fm, sx) = (
            self.bitrate,
            self.complexity,
            self.vbr,
            self.lsb_depth,
            self.dbg.on,
            self.bandwidth,
            self.force_ch,
            self.application,
            self.force_mode,
            self.kernels,
        );
        *self = Self::build(self.ch);
        self.bitrate = bitrate;
        self.complexity = complexity;
        self.vbr = vbr;
        self.lsb_depth = lsb;
        self.bandwidth = bw;
        self.force_ch = fc;
        self.application = app;
        self.force_mode = fm;
        self.kernels = sx;
        self.dbg.on = trace;
    }

    /// Reproduces a **stock x86-64 libopus** (CMake defaults, AVX2+FMA CPU)
    /// instead of plain-C libopus: the float kernels that build dispatches to
    /// (`celt_inner_prod_sse`, `dual_inner_prod_sse`, `celt_pitch_xcorr_avx2`,
    /// `comb_filter_const_sse`, `op_pvq_search_sse2`,
    /// `silk_inner_product_FLP_avx2`; see `stock_x86.rs`) sum in a different
    /// order, use FMA, and the PVQ search uses `rcpps`/`rsqrtps`. Packets then
    /// match `opus_encode_float` of such a build on the same CPU (the hardware
    /// reciprocal estimates are implementation-defined), are valid Opus for any
    /// decoder, and the encoder is faster. Returns whether the mode is on: it
    /// needs x86-64 with AVX2 and FMA, as stock libopus would otherwise pick
    /// other kernels. Off by default.
    pub fn set_stock_x86_kernels(&mut self, on: bool) -> bool {
        use crate::stock_x86::KernelMode;
        let ok = on && crate::stock_x86::supported();
        // Fast mode already runs the stock kernels, so it stays on.
        if ok && self.kernels == KernelMode::Exact {
            self.kernels = KernelMode::Stock;
        } else if !on && self.kernels == KernelMode::Stock {
            self.kernels = KernelMode::Exact;
        }
        ok
    }

    /// **EXPERIMENTAL** fast mode (x86-64 with AVX2+FMA, or aarch64 with NEON; returns
    /// whether it is on): on x86 the stock x86 kernels, on aarch64 reassociated NEON FMA
    /// sums (inner products, pitch cross-correlation), plus on both FMA on the stride-1
    /// spreading rotation and blocked linear-recurrence scans for the IIR chains
    /// (transient analysis, analysis downsampler). Packets are valid Opus but match no libopus build and have no
    /// reference to be checked against; the mode may change or be removed.
    pub fn set_fast(&mut self, on: bool) -> bool {
        use crate::stock_x86::KernelMode;
        let ok = on && crate::stock_x86::fast_supported();
        if ok {
            self.kernels = KernelMode::Fast;
        } else if self.kernels == KernelMode::Fast {
            self.kernels = KernelMode::Exact;
        }
        ok
    }

    /// Final range coder state of the last packet (`OPUS_GET_FINAL_RANGE`);
    /// the decoder reproduces it, which makes it a cheap integrity check.
    pub fn final_range(&self) -> u32 {
        self.final_range
    }

    /// Samples (48 kHz) of look-ahead the stream carries: the value for the
    /// Ogg `pre-skip` field (`OPUS_GET_LOOKAHEAD`).
    pub fn lookahead(&self) -> usize {
        match self.application {
            Application::RestrictedLowDelay => 120,
            Application::Audio => 120 + DELAY_COMP,
        }
    }

    /// Encodes one frame (`pcm`: interleaved 48 kHz f32 in [-1, 1], 120, 240,
    /// 480 or 960 samples per channel) into `out` and returns the packet size
    /// (TOC byte included), like `opus_encode_float`: `out.len()` is
    /// `max_data_bytes`, so a short buffer lowers the bitrate and, if it is too
    /// short to code anything, produces the same TOC-only/padded "PLC" packets.
    pub fn encode_float(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<usize, EncodeError> {
        let ch = self.ch;
        if pcm.is_empty() || !pcm.len().is_multiple_of(ch) {
            return Err(EncodeError::InvalidPcmLength);
        }
        self.encode_float_ahead(pcm, pcm.len() / ch, out)
    }

    /// Like [`encode_float`](Self::encode_float), but `pcm` holds the frame to
    /// code (`frame_size` samples per channel) followed by any look-ahead. The
    /// tonality analysis reads all of it, as libopus does with
    /// `analysis_frame_size` (libopusenc passes its whole buffer, up to 2 s).
    pub fn encode_float_ahead(
        &mut self,
        pcm_ahead: &[f32],
        frame_size: usize,
        out: &mut [u8],
    ) -> Result<usize, EncodeError> {
        let _kernels = crate::stock_x86::ModeGuard::new(self.kernels);
        let ch = self.ch;
        if !pcm_ahead.len().is_multiple_of(ch) || pcm_ahead.len() < frame_size * ch {
            return Err(EncodeError::InvalidPcmLength);
        }
        let frame = frame_size as i32;
        // 40 and 60 ms are single SILK-only frames; CELT/hybrid would need the repacketizer
        let silk_long = self.force_mode == Some(ForceMode::Silk)
            && self.application == Application::Audio
            && matches!(frame, 1920 | 2880);
        if !matches!(frame, 120 | 240 | 480 | 960) && !silk_long {
            return Err(EncodeError::InvalidFrameSize);
        }
        let pcm = &pcm_ahead[..frame_size * ch];
        // opus_encode_native: "just avoid insane packet sizes here".
        let mut max_data = out.len().min(1276 * 6) as i32;
        if max_data <= 0 {
            return Err(EncodeError::BufferTooSmall);
        }
        let out_data_bytes = max_data;
        // Opus layer: the tonality analysis runs on the raw input at complexity >= 7,
        // before any "too little space" early return.
        self.cur_analysis = if self.complexity >= 7 {
            self.analysis.run(pcm_ahead, pcm_ahead.len() / ch, frame as usize, ch, self.lsb_depth)
        } else {
            AnalysisInfo::default()
        };
        // `voice_ratio` is kept through digitally silent frames.
        let is_silence = {
            let m = crate::mathops::maxabs_seq(pcm);
            m <= 1.0f32 / (1u32 << self.lsb_depth) as f32
        };
        if !is_silence {
            self.voice_ratio = -1;
        }
        // Peak energy for the activity decision (only SILK uses it).
        if self.application == Application::Audio {
            let a = &self.cur_analysis;
            if (!a.valid || a.activity_probability > 0.1f32) && !is_silence {
                let e = frame_energy(pcm);
                let d = 0.999f32 * self.peak_energy;
                self.peak_energy = if d > e { d } else { e };
            }
        }
        // compute_stereo_width also advances its state on frames that end up TOC-only
        let stereo_w = if self.application == Application::Audio && ch == 2 && self.force_ch != Some(1) {
            self.width_mem.update(pcm, frame as usize)
        } else {
            0.0
        };
        self.detected_bw = None;
        if self.cur_analysis.valid {
            let a = &self.cur_analysis;
            let prob = if self.first {
                a.music_prob
            } else if self.prev_mode == Mode::Celt {
                a.music_prob_max
            } else {
                a.music_prob_min
            };
            self.voice_ratio = (0.5f64 + (100.0f32 * (1.0f32 - prob)) as f64).floor() as i32;
            self.detected_bw = crate::opus_layer::detected_bandwidth(true, a.bandwidth);
        }
        let frame_rate = 48000 / frame;
        // user_bitrate_to_bitrate
        let user = match self.bitrate {
            Bitrate::Auto => 60 * 48000 / frame + 48000 * ch as i32,
            Bitrate::Max => 1_500_000,
            Bitrate::Bits(b) => b,
        };
        let mut bitrate = user.min(bits_to_bitrate(max_data * 8, frame));
        let vbr = self.vbr.is_some();
        if !vbr {
            let cbr_bytes = ((bitrate_to_bits(bitrate, frame) + 4) / 8).min(max_data);
            bitrate = bits_to_bitrate(cbr_bytes * 8, frame);
            max_data = cbr_bytes.max(1);
        }
        if max_data < 3
            || bitrate < 3 * frame_rate * 8
            || (frame_rate < 50 && (max_data * frame_rate < 300 || bitrate < 2400))
        {
            // Too little space to code anything useful: a TOC-only ("PLC")
            // packet with the previous frame's mode and bandwidth, zero-padded
            // to max_data in CBR.
            let mut tocmode = self.mode;
            let mut fr = frame_rate;
            let mut bw = self.last_bw;
            let (mut packet_code, mut num_multiframes) = (0u8, 0u8);
            if fr > 100 {
                tocmode = Mode::Celt;
            }
            // 40 ms -> 2 x 20 ms if in CELT_ONLY or HYBRID mode
            if fr == 25 && tocmode != Mode::Silk {
                fr = 50;
                packet_code = 1;
            }
            // >= 60 ms frames: 1 x 60 ms, 2 x 40 ms, 2 x 60 ms
            if fr <= 16 {
                if out_data_bytes == 1 || (tocmode == Mode::Silk && fr != 10) {
                    tocmode = Mode::Silk;
                    packet_code = (fr <= 12) as u8;
                    fr = if fr == 12 { 25 } else { 16 };
                } else {
                    num_multiframes = (50 / fr) as u8;
                    fr = 50;
                    packet_code = 3;
                }
            }
            match tocmode {
                Mode::Silk if !matches!(bw, Bandwidth::Narrowband | Bandwidth::Mediumband | Bandwidth::Wideband) => {
                    bw = Bandwidth::Wideband
                }
                Mode::Celt if bw == Bandwidth::Mediumband => bw = Bandwidth::Narrowband,
                Mode::Hybrid
                    if matches!(
                        bw,
                        Bandwidth::Narrowband | Bandwidth::Mediumband | Bandwidth::Wideband | Bandwidth::SuperWideband
                    ) =>
                {
                    bw = Bandwidth::SuperWideband
                }
                _ => {}
            }
            self.final_range = 0;
            out[0] = gen_toc(tocmode, fr, bw, self.stream_ch) | packet_code;
            let mut ret = if packet_code <= 1 { 1 } else { 2 };
            if packet_code == 3 {
                out[1] = num_multiframes;
            }
            max_data = max_data.max(ret as i32);
            if vbr {
                return Ok(ret);
            }
            // opus_packet_pad(data, ret, max_data)
            let n = max_data as usize;
            if n > ret {
                let toc = out[0];
                let len = ret;
                ret = Self::pad_cbr_packet(out, toc, len, n);
            }
            return Ok(ret);
        }
        // Stream channels, bandwidth and (for AUDIO) mode of this frame. The
        // TOC-only early return above reports the previous frame's.
        use crate::opus_layer::{self as ol, EquivMode};
        let (mut sc, cur_bw);
        let mut mode = Mode::Celt;
        let mut red = Trans::default();
        let sel_bw;
        if self.application == Application::Audio {
            let w = stereo_w;
            let voice_est = ol::voice_estimate(self.voice_ratio);
            let fr = frame_rate;
            let mut equiv = ol::compute_equiv_rate(bitrate, ch as i32, fr, vbr, EquivMode::Unknown, self.complexity);
            sc = match self.force_ch {
                Some(c) if ch == 2 => c,
                _ if ch == 2 => ol::stream_channels(equiv, voice_est, self.stream_ch),
                _ => ch,
            };
            equiv = ol::compute_equiv_rate(bitrate, sc as i32, fr, vbr, EquivMode::Unknown, self.complexity);
            let prev_celt = (!self.first).then_some(self.prev_mode == Mode::Celt);
            mode = match self.force_mode {
                Some(ForceMode::Celt) => Mode::Celt,
                Some(ForceMode::Silk) => Mode::Silk,
                Some(ForceMode::Hybrid) => Mode::Hybrid,
                None if ol::mode_is_celt(equiv, voice_est, w, prev_celt, max_data, frame) => Mode::Celt,
                None => Mode::Silk,
            };
            // frames shorter than 10 ms cannot use SILK
            if mode != Mode::Celt && frame < 480 {
                mode = Mode::Celt;
            }
            // switching between CELT and SILK/hybrid: CELT redundancy frames; a switch to CELT
            // of a frame of 10 ms or more is delayed by one SILK/hybrid frame
            if !self.first
                && ((mode != Mode::Celt && self.prev_mode == Mode::Celt)
                    || (mode == Mode::Celt && self.prev_mode != Mode::Celt))
            {
                red.on = true;
                red.celt_to_silk = mode != Mode::Celt;
                if !red.celt_to_silk {
                    if frame >= 480 {
                        mode = self.prev_mode;
                        red.to_celt = true;
                    } else {
                        red.on = false;
                    }
                }
            }
            // delay a stereo -> mono transition by one frame so that SILK can downmix smoothly
            if sc == 1
                && self.prev_channels == 2
                && !self.silk_ctl.to_mono
                && mode != Mode::Celt
                && self.prev_mode != Mode::Celt
            {
                self.silk_ctl.to_mono = true;
                sc = 2;
            } else {
                self.silk_ctl.to_mono = false;
            }
            // bandwidth: rate-dependent while CELT codes the frame or SILK may switch its
            // internal rate; otherwise the previous one stays
            let celt = mode == Mode::Celt;
            let equiv_mode = compute_equiv_rate_mode(bitrate, sc as i32, fr, vbr, celt, self.complexity);
            let mut bw = self.st_bw;
            if celt || self.first || self.silk_ctl.allow_bandwidth_switch {
                let auto = ol::auto_bandwidth(
                    equiv_mode,
                    voice_est,
                    ch == 2 && self.force_ch != Some(1),
                    self.first,
                    self.auto_bw,
                );
                self.auto_bw = auto;
                bw = auto;
                // no switch to SWB/FB before SILK has fully switched to WB with the variable LP off
                if !self.first && !celt && !self.silk_ctl.in_wb_mode_without_variable_lp && bw.above_wb() {
                    bw = Bandwidth::Wideband;
                }
            }
            if self.bandwidth != Bandwidth::Auto {
                bw = self.bandwidth;
            }
            // no hybrid at unsafe CBR / max_data_bytes rates
            if !celt && bits_to_bitrate(max_data * 8, frame) < 15000 && bw.above_wb() {
                bw = Bandwidth::Wideband;
            }
            if self.bandwidth == Bandwidth::Auto {
                if let Some(d) = self.detected_bw {
                    bw = ol::limit_to_detected(bw, equiv_mode, d, sc as i32, celt);
                }
            }
            // CELT has no mediumband: libopus widens it to wideband
            if celt && bw == Bandwidth::Mediumband {
                bw = Bandwidth::Wideband;
            }
            self.st_bw = bw;
            sel_bw = bw;
            // SILK-only up to wideband, hybrid above (never to/from CELT)
            if mode != Mode::Celt {
                mode = if bw.above_wb() { Mode::Hybrid } else { Mode::Silk };
            }
            // 40/60 ms hybrid frames are repacketized 20 ms frames
            if mode == Mode::Hybrid && frame > 960 {
                return Err(EncodeError::Unsupported);
            }
            cur_bw = sel_bw;
        } else {
            sc = match self.force_ch {
                Some(c) if ch == 2 => c,
                _ => ch,
            };
            cur_bw = self.bandwidth_now();
            self.st_bw = cur_bw;
        }
        // CELT has no mediumband: libopus widens it to wideband
        let cur_bw = if mode == Mode::Celt && cur_bw == Bandwidth::Mediumband { Bandwidth::Wideband } else { cur_bw };
        self.cur_bw = cur_bw;
        // first frame at a new SILK internal rate: CELT redundancy frame first, and SILK is
        // primed without resetting its rate control (a CELT frame drops the pending switch)
        let bw_switch = std::mem::take(&mut self.silk_bw_switch);
        if bw_switch && mode != Mode::Celt {
            red.on = true;
            red.celt_to_silk = true;
            red.bw_switch = true;
        }
        if mode != Mode::Celt {
            return self.encode_silk_frame(
                pcm,
                frame,
                max_data,
                bitrate,
                vbr,
                is_silence,
                sc,
                mode == Mode::Hybrid,
                red,
                out,
            );
        }
        // Opus layer: stereo width reduction at low equivalent rates
        // (compute_equiv_rate, CELT-only).
        let equiv = ol::compute_equiv_rate(bitrate, sc as i32, frame_rate, vbr, EquivMode::Celt, self.complexity);
        let width = if equiv > 32000 {
            16384
        } else if equiv < 16000 {
            0
        } else {
            16384 - 2048 * (32000 - equiv) / (equiv - 14000)
        };
        // opus_encode_frame_native: the CELT frame gets max_data_bytes - 1 bytes
        // (at most 1275), the TOC takes the first byte.
        let nb_compr = (max_data.min(1276) - 1) as usize;
        self.stream_ch = sc;
        self.prev_channels = sc;
        // celt_encoder_ctl(OPUS_SET_BITRATE) caps the rate at 750000 per channel
        let vbr_bitrate = vbr.then(|| bitrate.min(750_000 * ch as i32));
        self.force_intra = false;
        self.disable_pf = false;
        self.celt_ai = self.cur_analysis;
        if !self.first && self.prev_mode != Mode::Celt {
            // switch from SILK/hybrid (frames < 10 ms): prime the CELT encoder
            let p = self.prefill_samples();
            self.celt_prefill(&p, vbr_bitrate, None);
        }
        let payload = self.encode_core(pcm, nb_compr, width, vbr_bitrate, None, false);
        self.mode = Mode::Celt;
        self.prev_mode = Mode::Celt;
        self.final_range = self.rng;
        self.last_bw = cur_bw;
        self.first = false;
        let toc = gen_toc(Mode::Celt, frame_rate, cur_bw, sc);
        let len = payload.len() + 1;
        out[0] = toc;
        out[1..len].copy_from_slice(&payload);
        Ok(Self::pad_cbr(out, toc, len, vbr, max_data))
    }

    /// CBR packets are padded to `max_data` bytes (`opus_packet_pad`: code 0
    /// becomes code 3 with zero padding). `out[..len]` holds the packet
    /// (TOC `toc` at `out[0]`); returns the final size.
    fn pad_cbr(out: &mut [u8], toc: u8, len: usize, vbr: bool, max_data: i32) -> usize {
        if !vbr && max_data as usize > len {
            let total = max_data as usize;
            let pad = total - (len - 1) - 2;
            if pad == 0 {
                out[0] = toc | 3;
                out.copy_within(1..len, 2);
                out[1] = 1;
            } else {
                let n255 = (pad - 1) / 255;
                let head = 2 + n255 + 1;
                out.copy_within(1..len, head);
                out[0] = toc | 3;
                out[1] = 1 | 0x40;
                out[2..2 + n255].fill(255);
                out[2 + n255] = (pad - 255 * n255 - 1) as u8;
                out[head + len - 1..total].fill(0);
            }
            return total;
        }
        len
    }

    /// `opus_packet_pad` of a packet whose frames are all empty (the TOC-only
    /// packets): code 3 with `n - 2` bytes of padding.
    fn pad_cbr_packet(out: &mut [u8], toc: u8, _len: usize, n: usize) -> usize {
        let nframes = match toc & 3 {
            0 => 1,
            3 => out[1] & 0x3f,
            _ => 2,
        };
        out[0] = (toc & !3) | 3;
        out[1] = nframes;
        if n > 2 {
            out[1] |= 0x40;
            let pad = n - 2;
            let n255 = (pad - 1) / 255;
            out[2..2 + n255].fill(255);
            out[2 + n255] = (pad - 255 * n255 - 1) as u8;
            out[3 + n255..n].fill(0);
        }
        n
    }

    /// SILK-only or hybrid frame (`opus_encode_frame_native` with `MODE_SILK_ONLY` /
    /// `MODE_HYBRID`), including the CELT redundancy frames of a mode switch.
    #[allow(clippy::too_many_arguments)]
    fn encode_silk_frame(
        &mut self,
        pcm: &[f32],
        frame: i32,
        max_data: i32,
        bitrate: i32,
        vbr: bool,
        is_silence: bool,
        sc: usize,
        hybrid: bool,
        red: Trans,
        out: &mut [u8],
    ) -> Result<usize, EncodeError> {
        let n = frame as usize;
        let max_f = max_data.min(1276);
        let frame_rate = 48000 / frame;
        // activity: VAD_NO_DECISION (-1) unless the analysis or silence tells
        let activity = if is_silence {
            0
        } else if self.cur_analysis.valid {
            if self.cur_analysis.activity_probability >= 0.1f32 {
                1
            } else {
                let noise = frame_energy(pcm);
                (self.peak_energy < 316.23f32 * noise) as i32
            }
        } else {
            -1
        };
        // size of the 5 ms CELT redundancy frame (0: not worth it)
        let mut red_on = red.on;
        let mut red_bytes = 0;
        if red_on {
            red_bytes = compute_redundancy_bytes(max_f, bitrate, frame_rate, sc as i32);
            red_on = red_bytes != 0;
        }
        let bits_target = (8 * (max_f - red_bytes)).min(bitrate_to_bits(bitrate, frame)) - 8;
        let total_rate = bits_to_bitrate(bits_target, frame);
        let cur_bw = self.cur_bw;
        // hybrid: SILK gets a share of the rate, the high band is faded out when
        // CELT gets few bits
        let mut silk_rate = total_rate;
        let mut hb_gain = 1.0f32;
        if hybrid {
            silk_rate = crate::opus_layer::silk_rate_for_hybrid(
                total_rate,
                cur_bw == Bandwidth::SuperWideband,
                frame == 960,
                vbr,
                false,
                sc as i32,
            );
            let celt_rate = total_rate - silk_rate;
            hb_gain = 1.0f32 - crate::mathops::celt_exp2(-celt_rate as f32 * (1.0f32 / 1024.0f32));
        }
        let c = &mut self.silk_ctl;
        c.n_channels_api = self.ch;
        c.n_channels_internal = sc;
        c.api_sample_rate = 48000;
        c.bit_rate = silk_rate;
        c.payload_size_ms = 1000 * frame / 48000;
        c.complexity = self.complexity;
        c.desired_internal_sample_rate = match self.cur_bw {
            Bandwidth::Narrowband => 8000,
            Bandwidth::Mediumband => 12000,
            _ => 16000,
        };
        // hybrid never drops the SILK bandwidth below wideband
        c.min_internal_sample_rate = if hybrid { 16000 } else { 8000 };
        c.max_internal_sample_rate = 16000;
        let mut effective_max_rate = bits_to_bitrate(max_data * 8, frame);
        if frame_rate > 50 {
            effective_max_rate = effective_max_rate * 2 / 3;
        }
        if hybrid {
            effective_max_rate = i32::MAX;
        }
        if effective_max_rate < 8000 {
            c.max_internal_sample_rate = 12000;
            c.desired_internal_sample_rate = c.desired_internal_sample_rate.min(12000);
        }
        if effective_max_rate < 7000 {
            c.max_internal_sample_rate = 8000;
            c.desired_internal_sample_rate = c.desired_internal_sample_rate.min(8000);
        }
        c.use_cbr = !vbr;
        // ToC, redundancy bytes, and the redundancy position (and flag + size for hybrid)
        c.max_bits = (max_f - 1) * 8;
        if red_on && red_bytes >= 2 {
            c.max_bits -= red_bytes * 8 + 1;
            if hybrid {
                c.max_bits -= 20;
            }
        }
        if hybrid {
            if c.use_cbr {
                // CBR with non-SILK data to code: SILK becomes VBR and may steal up to
                // 25% of the remaining bits; CELT absorbs the variation
                let other_bits = ((c.max_bits - c.bit_rate * frame / 48000).max(0)) as i16 as i32;
                c.max_bits = (c.max_bits - other_bits * 3 / 4).max(0);
                c.use_cbr = false;
            } else {
                // SILK rate corresponding to the maximum number of bits
                let max_rate = crate::opus_layer::silk_rate_for_hybrid(
                    c.max_bits * 48000 / frame,
                    cur_bw == Bandwidth::SuperWideband,
                    frame == 960,
                    vbr,
                    false,
                    sc as i32,
                );
                c.max_bits = bitrate_to_bits(max_rate, frame);
            }
        }
        c.packet_loss_percentage = 0;
        c.use_in_band_fec = false;
        c.lbrr_coded = false;
        c.use_dtx = false;
        c.reduced_dependency = false;
        // dc_reject and the "ridiculous signal" filter, then the delay buffer
        let cc = self.ch;
        let mut buf = vec![0.0f32; pcm.len()];
        dc_reject(pcm, &mut buf, &mut self.hp_mem, cc);
        {
            if crate::mathops::sumsq_not_below(&buf, 1e9f32) {
                buf.fill(0.0);
                self.hp_mem = [0.0; 2];
            }
        }
        // the CELT input is delayed by the delay compensation, taken before the prefill below
        // overwrites the delay buffer
        let mut celt_in = (red_on || hybrid || !self.first && self.prev_mode == Mode::Celt || red.bw_switch)
            .then(|| self.celt_input(&buf, n));
        // coming from CELT: fresh SILK state, primed with the (faded in) end of the delay buffer
        let prefill = if red.bw_switch {
            2
        } else if !self.first && self.prev_mode == Mode::Celt {
            1
        } else {
            0
        };
        if prefill == 1 {
            self.silk = None;
        }
        let silk = self.silk.get_or_insert_with(|| Box::new(crate::silk_enc::enc_api::SilkEncoder::new()));
        if prefill != 0 {
            let off = (ENCODER_BUFFER - DELAY_COMP - 120) * cc;
            gain_fade(&mut self.delay_buf[off..off + 120 * cc], 0.0, 1.0, cc);
            self.delay_buf[..off].fill(0.0);
            let mut unused = RangeEncoder::new(1);
            silk.encode(&mut self.silk_ctl, &self.delay_buf, ENCODER_BUFFER, &mut unused, prefill, activity)
                .map_err(|_| EncodeError::Unsupported)?;
            self.silk_ctl.opus_can_switch = false;
        }
        let mut enc = RangeEncoder::new(max_data as usize - 1);
        let nb =
            silk.encode(&mut self.silk_ctl, &buf, n, &mut enc, 0, activity).map_err(|_| EncodeError::Unsupported)?;
        let curr_bw = if hybrid {
            cur_bw
        } else {
            match self.silk_ctl.internal_sample_rate {
                8000 => Bandwidth::Narrowband,
                12000 => Bandwidth::Mediumband,
                _ => Bandwidth::Wideband,
            }
        };
        self.silk_ctl.opus_can_switch = self.silk_ctl.switch_ready;
        let mut red = red;
        if nb != 0 && self.silk_ctl.opus_can_switch {
            // last frame at this internal rate: a CELT redundancy frame follows it and the next
            // frame starts at the new rate
            red_bytes = compute_redundancy_bytes(max_f, bitrate, frame_rate, sc as i32);
            red_on = red_bytes != 0;
            red.celt_to_silk = false;
            self.silk_bw_switch = true;
            if red_on && celt_in.is_none() {
                celt_in = Some(self.celt_input(&buf, n));
            }
        }
        if hybrid {
            let celt_in = celt_in.take().unwrap();
            return self.finish_hybrid(
                &buf, celt_in, enc, nb, frame, max_data, bitrate, silk_rate, hb_gain, vbr, sc, red, red_on, red_bytes,
                out,
            );
        }
        // stereo width for the (redundancy) CELT frames
        let equiv = crate::opus_layer::compute_equiv_rate(
            bitrate,
            sc as i32,
            frame_rate,
            vbr,
            crate::opus_layer::EquivMode::Silk,
            self.complexity,
        );
        let width = if equiv > 32000 {
            16384
        } else if equiv < 16000 {
            0
        } else {
            16384 - 2048 * (32000 - equiv) / (equiv - 14000)
        };
        // the delay buffer keeps the last samples for a later CELT frame
        self.push_delay(&buf, n);
        self.fade_celt_input(celt_in.as_deref_mut(), 1.0, width);
        let toc = gen_toc(Mode::Silk, frame_rate, curr_bw, sc);
        // the CELT redundancy frames follow the bandwidth SILK ended up with
        self.cur_bw = curr_bw;
        self.stream_ch = sc;
        self.prev_channels = sc;
        self.mode = Mode::Silk;
        self.prev_mode = if red.to_celt { Mode::Celt } else { Mode::Silk };
        self.last_bw = self.st_bw;
        self.first = false;
        if nb == 0 {
            self.final_range = 0;
            out[0] = toc;
            return Ok(1);
        }
        // the redundancy is inferred from the length in SILK-only mode
        let mut redundancy = red_on;
        if enc.tell() + 17 <= 8 * (max_f - 1) {
            if redundancy {
                enc.bit_logp(red.celt_to_silk, 1);
                let max_red = (max_f - 1) - ((enc.tell() + 7) >> 3);
                red_bytes = red_bytes.min(max_red).max(2).min(257);
            }
        } else {
            redundancy = false;
        }
        if !redundancy {
            red_bytes = 0;
            self.silk_bw_switch = false;
        }
        let mut ret = ((enc.tell() + 7) >> 3) as usize;
        enc.done();
        let main_rng = enc.rng();
        let busted = enc.tell() > (max_f - 1) * 8;
        let bytes = enc.bytes();
        out[0] = toc;
        self.final_range = main_rng;
        let (mut red_data, mut red_rng) = (Vec::new(), 0u32);
        if redundancy {
            // 5 ms CELT frame: before the SILK frame's data it was coded for (CELT -> SILK) it
            // leaves a fresh CELT state, after it (SILK -> CELT) the next frame continues from it
            let pb = celt_in.as_deref().unwrap();
            self.celt_ai = self.cur_analysis;
            if red.celt_to_silk {
                (red_data, red_rng) = self.celt_redundant(&pb[..240 * cc], red_bytes as usize);
                self.reset_celt();
            } else {
                (red_data, red_rng) = self.celt_redundant_after(pb, n, red_bytes as usize);
            }
        }
        if busted {
            // tell the decoder to call the PLC
            out[1] = 0;
            self.final_range = 0;
            ret = 1;
        } else {
            out[1..1 + ret].copy_from_slice(&bytes[..ret]);
            if !redundancy {
                // trailing zero bytes are implicit in SILK-only packets
                while ret > 2 && out[ret] == 0 {
                    ret -= 1;
                }
            }
        }
        out[1 + ret..1 + ret + red_data.len()].copy_from_slice(&red_data);
        self.final_range ^= red_rng;
        Ok(Self::pad_cbr(out, toc, ret + 1 + red_bytes as usize, vbr, max_data))
    }

    /// Second half of a hybrid frame: the CELT bands from 17 up are coded on the
    /// range coder that already holds the SILK frame.
    #[allow(clippy::too_many_arguments)]
    fn finish_hybrid(
        &mut self,
        buf: &[f32],
        mut celt_in: Vec<f32>,
        mut enc: RangeEncoder,
        silk_bytes: i32,
        frame: i32,
        max_data: i32,
        bitrate: i32,
        silk_rate: i32,
        hb_gain: f32,
        vbr: bool,
        sc: usize,
        red: Trans,
        red_on: bool,
        mut red_bytes: i32,
        out: &mut [u8],
    ) -> Result<usize, EncodeError> {
        use crate::opus_layer::{self as ol, EquivMode};
        let n = frame as usize;
        let cc = self.ch;
        let max_f = max_data.min(1276);
        let frame_rate = 48000 / frame;
        let cur_bw = self.cur_bw;
        let toc = gen_toc(Mode::Hybrid, frame_rate, cur_bw, sc);
        self.stream_ch = sc;
        let new_prev = if red.to_celt { Mode::Celt } else { Mode::Hybrid };
        if silk_bytes == 0 {
            // SILK DTX frame
            self.push_delay(buf, n);
            self.prev_channels = sc;
            self.mode = Mode::Hybrid;
            self.prev_mode = new_prev;
            self.last_bw = cur_bw;
            self.first = false;
            self.final_range = 0;
            out[0] = toc;
            return Ok(1);
        }
        // CELT priming after a mode switch reads the delay buffer before this frame enters it
        let switched = !self.first && self.prev_mode != Mode::Hybrid;
        let prefill_in = switched.then(|| self.prefill_samples());
        // the delay buffer is updated before the fades, which must not reach SILK
        self.push_delay(buf, n);
        // stereo width: SILK decides it for stereo streams
        let width = if sc == 2 {
            self.silk_ctl.stereo_width_q14
        } else {
            let equiv = ol::compute_equiv_rate(bitrate, sc as i32, frame_rate, vbr, EquivMode::Silk, self.complexity);
            if equiv > 32000 {
                16384
            } else if equiv < 16000 {
                0
            } else {
                16384 - 2048 * (32000 - equiv) / (equiv - 14000)
            }
        };
        self.fade_celt_input(Some(&mut celt_in), hb_gain, width);
        // redundancy flag (and its position and size): only when there is room for it
        let mut redundancy = red_on;
        if enc.tell() + 17 + 20 <= 8 * (max_f - 1) {
            enc.bit_logp(redundancy, 12);
            if redundancy {
                enc.bit_logp(red.celt_to_silk, 1);
                // reserve the 8 bits for the redundancy length and a few bits for CELT
                let max_red = (max_f - 1) - ((enc.tell() + 8 + 3 + 7) >> 3);
                red_bytes = red_bytes.min(max_red).max(2).min(257);
                enc.uint((red_bytes - 2) as u32, 256);
            }
        } else {
            redundancy = false;
        }
        if !redundancy {
            red_bytes = 0;
        }
        let nb_compr = (max_f - 1 - red_bytes) as usize;
        enc.shrink(nb_compr);
        // CELT_SET_PREDICTION(2): normal inter-frame prediction
        self.force_intra = false;
        self.disable_pf = false;
        self.celt_ai = self.cur_analysis;
        self.celt_silk = (self.silk_ctl.signal_type, self.silk_ctl.offset);
        let (mut red_data, mut red_rng) = (Vec::new(), 0u32);
        if redundancy && red.celt_to_silk {
            (red_data, red_rng) = self.celt_redundant(&celt_in[..240 * cc], red_bytes as usize);
        }
        // CELT rate: VBR gets what SILK leaves (unconstrained); CBR fills the packet
        let celt_rate = bitrate - silk_rate;
        let vbr_bitrate = if vbr && celt_rate > 500 { Some(celt_rate.min(750_000 * cc as i32)) } else { None };
        if let Some(p) = prefill_in {
            self.celt_prefill(&p, vbr_bitrate, Some(HybridIn { enc: None }));
        }
        let payload = if enc.tell() > 8 * nb_compr as i32 {
            // the SILK part busted the budget: CELT is skipped and the packet
            // becomes a PLC frame below
            self.last_tell = enc.tell();
            Vec::new()
        } else {
            self.encode_core(&celt_in, nb_compr, width, vbr_bitrate, Some(HybridIn { enc: Some(enc) }), true)
        };
        let main_rng = self.rng;
        if redundancy && !red.celt_to_silk {
            (red_data, red_rng) = self.celt_redundant_after(&celt_in, n, red_bytes as usize);
        }
        self.prev_channels = sc;
        self.mode = Mode::Hybrid;
        self.prev_mode = new_prev;
        self.last_bw = cur_bw;
        self.first = false;
        self.final_range = main_rng ^ red_rng;
        out[0] = toc;
        let mut ret = payload.len();
        if self.last_tell > (max_f - 1) * 8 {
            // tell the decoder to call the PLC
            out[1] = 0;
            self.final_range = 0;
            ret = 1;
        } else {
            out[1..1 + ret].copy_from_slice(&payload);
        }
        out[1 + ret..1 + ret + red_data.len()].copy_from_slice(&red_data);
        Ok(Self::pad_cbr(out, toc, ret + 1 + red_bytes as usize, vbr, max_data))
    }

    /// CELT `OPUS_RESET_STATE`: clears the coding state of the CELT encoder
    /// (everything from `rng` on) and keeps its settings; the Opus layer is untouched.
    fn reset_celt(&mut self) {
        self.fe = Frontend::new(self.ch);
        self.old_band_e = [0.0; 2 * NB_EBANDS];
        self.old_log_e = [-28.0; 2 * NB_EBANDS];
        self.old_log_e2 = [-28.0; 2 * NB_EBANDS];
        self.energy_error = [0.0; 2 * NB_EBANDS];
        self.delayed_intra = 1.0;
        self.spread_decision = 2;
        self.tonal_average = 256;
        self.hf_average = 0;
        self.tapset_decision = 0;
        self.intensity = 0;
        self.stereo_saving = 0.0;
        self.last_coded_bands = 0;
        self.consec_transient = 0;
        self.rng = 0;
        self.celt_ai = AnalysisInfo::default();
        self.celt_silk = (0, 0);
        self.pf = PfState { period: 0, gain: 0.0, tapset: 0 };
        self.spec_avg = 0.0;
        self.vbr_reservoir = 0;
        self.vbr_drift = 0;
        self.vbr_offset = 0;
        self.vbr_count = 0;
    }

    /// The `Fs/400` samples (2.5 ms) of the delay buffer that precede the delay-compensated
    /// frame (`tmp_prefill`): the CELT encoder is primed with them after a mode switch.
    fn prefill_samples(&self) -> Vec<f32> {
        let cc = self.ch;
        let total = if self.application == Application::Audio { DELAY_COMP } else { 0 };
        self.delay_buf[(ENCODER_BUFFER - total - 120) * cc..][..120 * cc].to_vec()
    }

    /// Prefill frame: one 2.5 ms frame coded into a 2-byte buffer, only for its effect on
    /// the CELT state.
    fn celt_prime(&mut self, samples: &[f32], vbr_bitrate: Option<i32>, hy: Option<HybridIn>) {
        let saved = self.last_tell;
        self.encode_core(samples, 2, 16384, vbr_bitrate, hy, true);
        self.last_tell = saved;
    }

    /// CELT prefill after a mode switch (`OPUS_RESET_STATE`, a prefill frame, then
    /// `CELT_SET_PREDICTION(0)` for the real frame).
    fn celt_prefill(&mut self, samples: &[f32], vbr_bitrate: Option<i32>, hy: Option<HybridIn>) {
        self.reset_celt();
        self.celt_prime(samples, vbr_bitrate, hy);
        self.force_intra = true;
        self.disable_pf = true;
    }

    /// SILK -> CELT redundancy frame of a SILK/hybrid frame of `n` samples whose
    /// delay-compensated, faded input is `pb`: fresh CELT state, prefilled with the 2.5 ms
    /// before the last 5 ms, which are then coded in `bytes` bytes.
    fn celt_redundant_after(&mut self, pb: &[f32], n: usize, bytes: usize) -> (Vec<u8>, u32) {
        let cc = self.ch;
        self.reset_celt();
        self.force_intra = true;
        self.disable_pf = true;
        let prime = pb[(n - 240 - 120) * cc..][..120 * cc].to_vec();
        self.celt_prime(&prime, None, None);
        self.celt_redundant(&pb[(n - 240) * cc..][..240 * cc], bytes)
    }

    /// Input of the CELT part of a SILK/hybrid frame (`pcm_buf`): the DC-rejected frame `buf`
    /// delayed by the delay compensation.
    fn celt_input(&self, buf: &[f32], n: usize) -> Vec<f32> {
        let cc = self.ch;
        let d = if self.application == Application::Audio { DELAY_COMP } else { 0 };
        let mut v = vec![0.0f32; n * cc];
        v[..d.min(n) * cc].copy_from_slice(&self.delay_buf[(ENCODER_BUFFER - d) * cc..][..d.min(n) * cc]);
        if n > d {
            v[d * cc..].copy_from_slice(&buf[..(n - d) * cc]);
        }
        v
    }

    /// High-band gain fade and stereo width reduction of the CELT input (`pb`, when it is
    /// needed) and the state they carry from frame to frame.
    fn fade_celt_input(&mut self, pb: Option<&mut [f32]>, hb_gain: f32, width: i32) {
        let cc = self.ch;
        let (g1, w1) = (self.prev_hb_gain, self.width_q14);
        self.prev_hb_gain = hb_gain;
        let wide = cc == 2 && (w1 < 16384 || width < 16384);
        if wide {
            self.width_q14 = width;
        }
        if let Some(pb) = pb {
            if g1 < 1.0 || hb_gain < 1.0 {
                gain_fade(pb, g1, hb_gain, cc);
            }
            if wide {
                stereo_fade(pb, w1 as f32 * (1.0f32 / 16384.0f32), width as f32 * (1.0f32 / 16384.0f32));
            }
        }
    }

    /// 5 ms CELT redundancy frame (start band 0, CBR, `bytes` bytes) of the 240 samples
    /// at `pcm`; returns its bytes and final range.
    fn celt_redundant(&mut self, pcm: &[f32], bytes: usize) -> (Vec<u8>, u32) {
        let saved = self.last_tell;
        let out = self.encode_core(pcm, bytes, 16384, None, None, true);
        self.last_tell = saved;
        (out, self.rng)
    }

    /// Appends `n` DC-rejected samples to the delay buffer (the part of
    /// `opus_encode_frame_native` that updates `st->delay_buffer`).
    fn push_delay(&mut self, buf: &[f32], n: usize) {
        let cc = self.ch;
        let mut pb = vec![0.0f32; (DELAY_COMP + n) * cc];
        pb[..DELAY_COMP * cc].copy_from_slice(&self.delay_buf[(ENCODER_BUFFER - DELAY_COMP) * cc..]);
        pb[DELAY_COMP * cc..].copy_from_slice(buf);
        if ENCODER_BUFFER > n + DELAY_COMP {
            let keep = (ENCODER_BUFFER - n - DELAY_COMP) * cc;
            self.delay_buf.copy_within(n * cc..n * cc + keep, 0);
            self.delay_buf[keep..].copy_from_slice(&pb);
        } else {
            self.delay_buf.copy_from_slice(&pb[(n + DELAY_COMP - ENCODER_BUFFER) * cc..]);
        }
    }

    fn build(ch: usize) -> Self {
        OpusEncoder {
            ch,
            stream_ch: ch,
            prev_channels: 0,
            force_ch: None,
            kernels: crate::stock_x86::KernelMode::Exact,
            force_mode: None,
            prev_mode: Mode::Celt,
            force_intra: false,
            disable_pf: false,
            silk: None,
            silk_ctl: Default::default(),
            peak_energy: 0.0,
            hp_mem: [0.0; 2],
            fe: Frontend::new(ch),
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            energy_error: [0.0; 2 * NB_EBANDS],
            delayed_intra: 1.0,
            spread_decision: 2,
            tonal_average: 256,
            hf_average: 0,
            tapset_decision: 0,
            intensity: 0,
            stereo_saving: 0.0,
            width_q14: 16384,
            last_coded_bands: 0,
            consec_transient: 0,
            rng: 0,
            pf: PfState { period: 0, gain: 0.0, tapset: 0 },
            vbr: Some(true),
            analysis: TonalityAnalysis::new(),
            cur_analysis: AnalysisInfo::default(),
            celt_ai: AnalysisInfo::default(),
            celt_silk: (0, 0),
            spec_avg: 0.0,
            vbr_reservoir: 0,
            vbr_drift: 0,
            vbr_offset: 0,
            vbr_count: 0,
            complexity: 9,
            bitrate: Bitrate::Auto,
            lsb_depth: 24,
            application: Application::RestrictedLowDelay,
            delay_buf: vec![0.0; ENCODER_BUFFER * ch],
            last_tell: 0,
            prev_hb_gain: 1.0,
            bandwidth: Bandwidth::Auto,
            last_bw: Bandwidth::Fullband,
            st_bw: Bandwidth::Fullband,
            silk_bw_switch: false,
            cur_bw: Bandwidth::Fullband,
            auto_bw: Bandwidth::Fullband,
            first: true,
            voice_ratio: -1,
            detected_bw: None,
            width_mem: Default::default(),
            mode: Mode::Hybrid,
            final_range: 0,
            dbg: Dbg { on: false },
        }
    }

    /// Frame encoder. CBR: `nbytes` payload bytes. VBR (`vbr_bitrate` set):
    /// `nbytes` is the cap; the size comes from `compute_vbr` and the reservoir.
    fn encode_core(
        &mut self,
        pcm: &[f32],
        nbytes: usize,
        width_q14: i32,
        vbr_bitrate: Option<i32>,
        hy: Option<HybridIn>,
        prepared: bool,
    ) -> Vec<u8> {
        let hybrid = hy.is_some();
        let prepared = prepared || hybrid;
        let (silk_signal_type, silk_offset) = self.celt_silk;
        // hybrid: the range coder already holds the SILK frame, `pcm` is the
        // dc-rejected, delay-compensated, gain-faded input
        let mut hy_enc = hy.and_then(|h| h.enc);
        // `cc`: channels of the input (CELT `CC`), `ch`: channels coded in the
        // stream (CELT `C`); they differ when a stereo input is coded as mono.
        let cc = self.ch;
        let ch = self.stream_ch;
        let an_info = self.celt_ai;
        let n = pcm.len() / cc;
        let lm: usize = match n {
            120 => 0,
            240 => 1,
            480 => 2,
            960 => 3,
            _ => panic!("bad frame size"),
        };
        #[allow(non_snake_case)]
        let LM = lm;
        let end = self.cur_bw.end_band();
        let start = if hybrid { 17usize } else { 0 };
        let (tell0, tell0_frac) = hy_enc.as_ref().map_or((1, 8), |e| (e.tell(), e.tell_frac() as i32));
        let nb_filled = if hybrid { (tell0 + 4) >> 3 } else { 0 };
        // Byte budget. VBR starts from the cap the Opus layer hands to CELT
        // (`nbytes`, at most 1275) and is cut down by the CVBR bound, by
        // silence, and finally by the VBR target.
        let constrained = !hybrid && self.vbr.unwrap_or(false);
        let (mut nb_compressed, storage, vbr_rate, effective_bytes, equiv_rate) = if let Some(bitrate) = vbr_bitrate {
            let vbr_rate = ((bitrate as i64 * 6 / (6 * 48000 / n as i64)) as i32) << 3;
            let nbc = nbytes as i32;
            let ov = (40 * ch as i32 + 20) * ((400 >> LM) - 50);
            let eq = ((nbc * 8 * 50) << (3 - LM)).min(i32::MAX) - ov;
            (nbc, nbytes, vbr_rate, vbr_rate >> 6, eq.min(bitrate - ov))
        } else {
            let ov = (40 * ch as i32 + 20) * ((400 >> LM) - 50);
            (nbytes as i32, nbytes, 0, nbytes as i32 - nb_filled, ((nbytes as i32 * 8 * 50) << (3 - LM)) - ov)
        };
        let mut nb_available_bytes = nb_compressed - nb_filled;
        let mut shrink_to: Option<usize> = None;
        if vbr_rate > 0 && constrained {
            let max_allowed = ((vbr_rate + vbr_rate - self.vbr_reservoir) >> 6).max(2).min(nb_available_bytes);
            if max_allowed < nb_available_bytes {
                nb_compressed = nb_filled + max_allowed;
                nb_available_bytes = max_allowed;
                shrink_to = Some(max_allowed as usize);
            }
        }
        let mut total_bits = nb_compressed * 8;
        let mut effective_bytes = effective_bytes;
        let dbg = &self.dbg;
        dbg.one("frame", n as i32);
        let mut buf = vec![0.0f32; pcm.len()];
        if prepared {
            buf.copy_from_slice(pcm);
        } else {
            dc_reject(pcm, &mut buf, &mut self.hp_mem, cc);
            // opus_encode_native (float API): filters out NaNs and ridiculous signals
            // by clearing the frame and the high-pass memory.
            if crate::mathops::sumsq_not_below(&buf, 1e9f32) {
                buf.fill(0.0);
                self.hp_mem = [0.0; 2];
            }
        }
        if !prepared && self.application == Application::Audio {
            // opus_encode_frame_native: the CELT frame is the input delayed by
            // `delay_compensation`; the delay buffer keeps the most recent samples.
            let mut pb = vec![0.0f32; (DELAY_COMP + n) * cc];
            pb[..DELAY_COMP * cc].copy_from_slice(&self.delay_buf[(ENCODER_BUFFER - DELAY_COMP) * cc..]);
            pb[DELAY_COMP * cc..].copy_from_slice(&buf);
            if ENCODER_BUFFER > n + DELAY_COMP {
                let keep = (ENCODER_BUFFER - n - DELAY_COMP) * cc;
                self.delay_buf.copy_within(n * cc..n * cc + keep, 0);
                self.delay_buf[keep..].copy_from_slice(&pb);
            } else {
                self.delay_buf.copy_from_slice(&pb[(n + DELAY_COMP - ENCODER_BUFFER) * cc..]);
            }
            buf.copy_from_slice(&pb[..n * cc]);
        }
        if !prepared {
            // a CELT frame after hybrid frames fades the high band back in
            if self.prev_hb_gain < 1.0 {
                gain_fade(&mut buf, self.prev_hb_gain, 1.0, cc);
            }
            self.prev_hb_gain = 1.0;
            if cc == 2 && (self.width_q14 < 16384 || width_q14 < 16384) {
                stereo_fade(
                    &mut buf,
                    self.width_q14 as f32 * (1.0f32 / 16384.0f32),
                    width_q14 as f32 * (1.0f32 / 16384.0f32),
                );
                self.width_q14 = width_q14;
            }
        }
        // Reduces the likelihood of energy instability on fricatives at low
        // bitrate in hybrid mode, while keeping real transients on vowels.
        let allow_weak = hybrid && effective_bytes < 15 && silk_signal_type != 2;
        let mut prep = self.fe.prepare(&buf, self.complexity, self.lsb_depth, ch, allow_weak, dbg);
        // the silence flag only exists when the range coder is still empty
        let silence = prep.silence && tell0 == 1;
        let mut tf_estimate = prep.tf_estimate;
        let mut enc = hy_enc.take().unwrap_or_else(|| RangeEncoder::new(storage));
        if let Some(sz) = shrink_to {
            enc.shrink(sz);
        }
        if tell0 == 1 {
            enc.bit_logp(silence, 15); // silence flag
        }
        if silence {
            if vbr_rate > 0 {
                nb_compressed = nb_compressed.min(nb_filled + 2);
                effective_bytes = nb_compressed;
                total_bits = nb_compressed * 8;
                nb_available_bytes = 2;
                enc.shrink(nb_compressed as usize);
            }
            let t = total_bits - enc.tell();
            enc.add_nbits_total(t);
        }
        // Prefilter: `tell` is 1 here unless silence moved it to the payload end.
        let pf_enabled = nb_available_bytes > 12 * ch as i32
            && !hybrid
            && !silence
            && enc.tell() + 16 <= total_bits
            && !self.disable_pf;
        let tapset_decision = self.tapset_decision as usize;
        let pf = self.fe.run_prefilter(
            &mut prep,
            pf_enabled,
            self.complexity,
            nb_available_bytes,
            &mut self.pf,
            tapset_decision,
            an_info.valid.then_some(an_info.max_pitch_ratio),
        );
        if !pf.pf_on {
            // C: `tell` is reset to the whole payload after a silence flag, so
            // no postfilter flag follows it (matters for the final `rng`).
            if !hybrid && !silence && enc.tell() + 16 <= total_bits {
                enc.bit_logp(false, 1);
            }
        } else {
            enc.bit_logp(true, 1);
            let pi = pf.pitch_index + 1;
            let octave = (32 - (pi as u32).leading_zeros()) as i32 - 5;
            enc.uint(octave as u32, 6);
            enc.bits((pi - (16 << octave)) as u32, (4 + octave) as u32);
            enc.bits(pf.qg as u32, 3);
            enc.icdf(tapset_decision, &[2, 1, 0], 2);
        }
        let pitch_change = (pf.gain1 > 0.4f32 || self.pf.gain > 0.4f32)
            && (!an_info.valid || an_info.tonality as f64 > 0.3)
            && (pf.pitch_index as f64 > 1.26 * self.pf.period as f64
                || (pf.pitch_index as f64) < 0.79 * self.pf.period as f64);
        let mut is_transient = prep.is_transient;
        let mut transient_got_disabled = false;
        if LM > 0 && enc.tell() + 3 <= total_bits {
            // short blocks iff transient
        } else {
            is_transient = false;
            transient_got_disabled = true;
        }
        let an = self.fe.transform(&prep.inb, LM, is_transient, end, ch);
        dbg.f("freq", &an.freq);
        dbg.f("bandE", &an.band_e[..ch * NB_EBANDS]);
        dbg.f("bandLogE", &an.band_log_e[..ch * NB_EBANDS]);
        dbg.f("X", &an.x);
        let mut an = an;
        let mut band_log_e = an.band_log_e;
        let mut band_log_e2 = band_log_e;
        // Complexity >= 8: on transient frames the dynalloc analysis compares
        // against the energies of a second, long-block MDCT (`secondMdct`).
        if is_transient && self.complexity >= 8 {
            let long = self.fe.transform(&prep.inb, LM, false, end, ch);
            band_log_e2 = long.band_log_e;
            for c in 0..ch {
                for i in 0..end {
                    band_log_e2[NB_EBANDS * c + i] += 0.5f32 * LM as f32;
                }
            }
        }
        // Temporal VBR (float build: the shifts are identities).
        let temporal_vbr = {
            let mut follow = -10.0f32;
            let mut frame_avg = 0.0f32;
            let offset = if is_transient { 0.5f32 * LM as f32 } else { 0.0 };
            for i in start..end {
                follow = max32(follow - 1.0f32, band_log_e[i] - offset);
                if ch == 2 {
                    follow = max32(follow, band_log_e[i + NB_EBANDS] - offset);
                }
                frame_avg += follow;
            }
            frame_avg /= (end - start) as f32;
            let tv = ming(3.0f32, max32(-1.5f32, frame_avg - self.spec_avg));
            self.spec_avg += 0.02f32 * tv;
            tv
        };
        // Last chance to catch a transient missed by the time-domain analysis.
        if LM > 0
            && enc.tell() + 3 <= total_bits
            && !is_transient
            && self.complexity >= 5
            && !hybrid
            && patch_transient_decision(&band_log_e, &self.old_band_e, start, end, ch)
        {
            is_transient = true;
            an = self.fe.transform(&prep.inb, LM, true, end, ch);
            band_log_e = an.band_log_e;
            for c in 0..ch {
                for i in 0..end {
                    band_log_e2[NB_EBANDS * c + i] += 0.5f32 * LM as f32;
                }
            }
            tf_estimate = 0.2f32;
        }
        if LM > 0 && enc.tell() + 3 <= total_bits {
            enc.bit_logp(is_transient, 3);
        }
        let d = dynalloc_analysis(
            ch,
            &band_log_e,
            &band_log_e2,
            &self.old_band_e,
            LM,
            effective_bytes,
            is_transient,
            prep.tone_freq,
            prep.toneishness,
            if vbr_rate > 0 { Some(constrained) } else { None },
            self.lsb_depth,
            an_info.valid.then_some(&an_info.leak_boost),
            start,
            end,
        );
        dbg.i("offsets", &d.offsets);
        dbg.i("importance", &d.importance);
        dbg.i("spread_weight", &d.spread_weight);
        dbg.f("maxDepth", &[d.max_depth]);
        dbg.one("tot_boost", d.tot_boost);
        let mut tf_res = [0i32; NB_EBANDS];
        let mut tf_select = 0;
        // CC==2 && C==1: the downmix lives in channel 0
        let tf_chan = if cc == 2 && ch == 1 { 0 } else { prep.tf_chan };
        let enable_tf =
            effective_bytes >= 15 * ch as i32 && !hybrid && self.complexity >= 2 && prep.toneishness < 0.98f32;
        if enable_tf {
            let lambda = 80.max(20480 / effective_bytes + 2);
            tf_select = tf_analysis(
                end,
                is_transient,
                &mut tf_res,
                lambda,
                &an.x[tf_chan * n..(tf_chan + 1) * n],
                LM,
                tf_estimate,
                &d.importance,
            );
        } else if hybrid && prep.weak_transient {
            // weak transients: long window plus TF resolution, which is imperfect
            // enough not to collapse the energy at low bitrate
            for v in tf_res.iter_mut().take(end) {
                *v = 1;
            }
        } else if hybrid && effective_bytes < 15 && silk_signal_type != 2 {
            // low-bitrate hybrid: 5 ms rather than 2.5 ms temporal resolution
            for v in tf_res.iter_mut().take(end) {
                *v = 0;
            }
            tf_select = is_transient as i32;
        } else {
            for v in tf_res.iter_mut() {
                *v = is_transient as i32;
            }
        }
        for c in 0..ch {
            for i in start..end {
                let k = i + c * NB_EBANDS;
                if (band_log_e[k] - self.old_band_e[k]).abs() < 2.0f32 {
                    band_log_e[k] -= 0.25f32 * self.energy_error[k];
                }
            }
        }
        // quant_coarse_energy (optionally two-pass for complexity >= 4)
        let mut error = [0.0f32; 2 * NB_EBANDS];
        {
            let mut two_pass = self.complexity >= 4;
            let mut intra = self.force_intra
                || (!two_pass
                    && self.delayed_intra > (2 * ch * (end - start)) as f32
                    && nb_available_bytes > (end - start) as i32 * ch as i32);
            let new_distortion = loss_distortion(&band_log_e, &self.old_band_e, start, end, ch);
            if enc.tell() + 3 > total_bits {
                two_pass = false;
                intra = false;
            }
            let mut max_decay = 16.0f32;
            if end - start > 10 {
                let m = 0.125f32 * nb_available_bytes as f32;
                max_decay = if max_decay < m { max_decay } else { m };
            }
            let start_state = enc.clone();
            let mut old_intra = self.old_band_e;
            let mut error_intra = [0.0f32; 2 * NB_EBANDS];
            let mut badness1 = 0;
            if two_pass || intra {
                badness1 = quant_coarse_energy_impl(
                    ch,
                    start,
                    end,
                    &band_log_e,
                    &mut old_intra,
                    total_bits,
                    &mut error_intra,
                    &mut enc,
                    LM,
                    true,
                    max_decay,
                );
            }
            if !intra {
                let intra_state = enc.clone();
                let tell_intra = enc.tell_frac();
                enc = start_state;
                let badness2 = quant_coarse_energy_impl(
                    ch,
                    start,
                    end,
                    &band_log_e,
                    &mut self.old_band_e,
                    total_bits,
                    &mut error,
                    &mut enc,
                    LM,
                    false,
                    max_decay,
                );
                // loss_rate is 0, so intra_bias is 0.
                if two_pass
                    && (badness1 < badness2 || (badness1 == badness2 && enc.tell_frac() as i32 > tell_intra as i32))
                {
                    enc = intra_state;
                    self.old_band_e = old_intra;
                    error = error_intra;
                    intra = true;
                }
            } else {
                self.old_band_e = old_intra;
                error = error_intra;
            }
            if intra {
                self.delayed_intra = new_distortion;
            } else {
                self.delayed_intra = (PRED_COEF[LM] * PRED_COEF[LM]) * self.delayed_intra + new_distortion;
            }
        }
        dbg.f("oldBandE", &self.old_band_e[..ch * NB_EBANDS]);
        dbg.f("error", &error[..ch * NB_EBANDS]);
        // tf_encode
        {
            let mut budget = (enc.storage() * 8) as i32;
            let mut tell = enc.tell();
            let mut logp = if is_transient { 2 } else { 4 };
            let tf_select_rsv = LM > 0 && tell + logp < budget;
            budget -= tf_select_rsv as i32;
            let (mut curr, mut tf_changed) = (0i32, 0usize);
            for i in start..end {
                if tell + logp <= budget {
                    enc.bit_logp((tf_res[i] ^ curr) != 0, logp as u32);
                    tell = enc.tell();
                    curr = tf_res[i];
                    tf_changed |= curr as usize;
                } else {
                    tf_res[i] = curr;
                }
                logp = if is_transient { 4 } else { 5 };
            }
            let t = &TF_SELECT_TABLE[LM];
            let it = is_transient as usize;
            let mut sel = tf_select;
            if tf_select_rsv && t[4 * it + tf_changed] != t[4 * it + 2 + tf_changed] {
                enc.bit_logp(sel != 0, 1);
            } else {
                sel = 0;
            }
            for v in tf_res.iter_mut().take(end).skip(start) {
                *v = t[4 * it + 2 * sel as usize + *v as usize] as i32;
            }
        }
        dbg.i("tf_res", &tf_res);
        dbg.one("tf_select", tf_select);
        // Spread decision: complexity 0 -> SPREAD_NONE.
        if enc.tell() + 4 <= total_bits {
            self.spread_decision = if hybrid {
                if self.complexity == 0 {
                    0
                } else if is_transient {
                    2
                } else {
                    3
                }
            } else if is_transient || self.complexity < 3 || nb_available_bytes < 10 * ch as i32 {
                if self.complexity == 0 {
                    0
                } else {
                    2
                }
            } else {
                spreading_decision(
                    ch,
                    &an.x,
                    &mut self.tonal_average,
                    self.spread_decision,
                    &mut self.hf_average,
                    &mut self.tapset_decision,
                    pf.pf_on && !is_transient,
                    end,
                    LM,
                    &d.spread_weight,
                )
            };
            enc.icdf(self.spread_decision as usize, &SPREAD_ICDF, 5);
        } else {
            self.spread_decision = 2;
        }
        dbg.one("spread", self.spread_decision);
        let mut cap = [0i32; NB_EBANDS];
        crate::rate::init_caps(&mut cap, LM, ch);
        dbg.i("cap", &cap);
        // Dynalloc coding
        let mut offsets = d.offsets;
        let mut dynalloc_logp = 6i32;
        let total_bits_f = total_bits << 3;
        let mut total_boost = 0i32;
        let mut tell = enc.tell_frac() as i32;
        for i in start..end {
            let width = (ch as i32 * (EBANDS[i + 1] - EBANDS[i]) as i32) << LM;
            let quanta = (width << 3).min((6 << 3).max(width));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            let mut j = 0i32;
            while tell + (loop_logp << 3) < total_bits_f - total_boost && boost < cap[i] {
                let flag = j < offsets[i];
                enc.bit_logp(flag, loop_logp as u32);
                tell = enc.tell_frac() as i32;
                if !flag {
                    break;
                }
                boost += quanta;
                total_boost += quanta;
                loop_logp = 1;
                j += 1;
            }
            if j > 0 {
                dynalloc_logp = (dynalloc_logp - 1).max(2);
            }
            offsets[i] = boost;
        }
        dbg.i("offsets_final", &offsets);
        let mut dual_stereo = false;
        if ch == 2 {
            const THRESH: [f32; 21] =
                [1., 2., 3., 4., 5., 6., 7., 8., 16., 24., 36., 44., 50., 56., 62., 67., 72., 79., 88., 106., 134.];
            const HYST: [f32; 21] =
                [1., 1., 1., 1., 1., 1., 1., 2., 2., 2., 2., 2., 2., 2., 3., 3., 4., 5., 6., 8., 8.];
            // Always use MS for 2.5 ms frames until we can do a better analysis.
            if LM != 0 {
                dual_stereo = stereo_analysis(&an.x, LM, n);
            }
            self.intensity = hysteresis_decision((equiv_rate / 1000) as f32, &THRESH, &HYST, self.intensity);
            self.intensity = self.intensity.max(start as i32).min(end as i32);
        }
        // Allocation trim
        let mut alloc_trim = 5i32;
        if tell + (6 << 3) <= total_bits_f - total_boost && start > 0 {
            self.stereo_saving = 0.0;
            enc.icdf(alloc_trim as usize, &TRIM_ICDF, 7);
            tell = enc.tell_frac() as i32;
        } else if tell + (6 << 3) <= total_bits_f - total_boost {
            alloc_trim = alloc_trim_analysis(
                ch,
                &an.x,
                &band_log_e,
                end,
                LM,
                n,
                &mut self.stereo_saving,
                tf_estimate,
                self.intensity,
                equiv_rate,
                an_info.valid.then_some(an_info.tonality_slope),
            );
            enc.icdf(alloc_trim as usize, &TRIM_ICDF, 7);
            tell = enc.tell_frac() as i32;
            dbg.one("alloc_trim", alloc_trim);
            dbg.one("tell_after_trim", tell);
        }
        // Variable bitrate: pick the final size of this frame.
        if vbr_rate > 0 {
            let mut min_allowed = ((tell + total_boost + (1 << 6) - 1) >> 6) + 2;
            if hybrid {
                // 37 bits must stay free to signal a redundancy frame
                min_allowed = min_allowed.max((tell0_frac + (37 << 3) + total_boost + (1 << 6) - 1) >> 6);
            }
            let lm_diff = 3 - LM as i32;
            nb_compressed = nb_compressed.min(1275 >> (3 - LM));
            let mut base_target = if hybrid {
                (vbr_rate - ((9 * ch as i32 + 4) << 3)).max(0)
            } else {
                vbr_rate - ((40 * ch as i32 + 20) << 3)
            };
            if constrained {
                base_target += self.vbr_offset >> lm_diff;
            }
            let mut target = if hybrid {
                // tonal frames (small offset) need more bits than noisy ones
                let mut t = base_target;
                if silk_offset < 100 {
                    t += (12 << 3) >> (3 - LM);
                }
                if silk_offset > 100 {
                    t -= (18 << 3) >> (3 - LM);
                }
                // boost transients and vowels with significant temporal spikes
                t += ((tf_estimate - 0.25f32) * (50 << 3) as f32) as i32;
                // a strong transient needs enough bits for the first two bands
                if tf_estimate > 0.7f32 {
                    t = t.max(50 << 3);
                }
                t
            } else {
                compute_vbr(
                    base_target,
                    LM,
                    equiv_rate,
                    self.last_coded_bands,
                    ch,
                    self.intensity,
                    constrained,
                    self.stereo_saving,
                    d.tot_boost,
                    tf_estimate,
                    pitch_change,
                    d.max_depth,
                    temporal_vbr,
                    an_info.valid.then_some((an_info.activity, an_info.tonality)),
                    dbg,
                )
            };
            dbg.one("vbr_target_pre", target);
            dbg.one("vbr_base", base_target);
            dbg.one("vbr_tell", tell);
            dbg.one("vbr_minallowed", min_allowed);
            // The current offset is removed from the target and the space used
            // so far is added.
            target += tell;
            let mut nb_avail = (target + (1 << 5)) >> 6;
            nb_avail = nb_avail.max(min_allowed).min(nb_compressed);
            let mut delta = target - vbr_rate;
            target = nb_avail << 6;
            if silence {
                nb_avail = 2;
                target = (2 * 8) << 3;
                delta = 0;
            }
            let alpha = if self.vbr_count < 970 {
                self.vbr_count += 1;
                1.0f32 / (self.vbr_count + 20) as f32
            } else {
                0.001f32
            };
            if constrained {
                self.vbr_reservoir += target - vbr_rate;
                self.vbr_drift += (alpha * ((delta * (1 << lm_diff)) - self.vbr_offset - self.vbr_drift) as f32) as i32;
                self.vbr_offset = -self.vbr_drift;
                if self.vbr_reservoir < 0 {
                    // Under the minimum: increase the rate, unless coding silence.
                    let adjust = (-self.vbr_reservoir) / (8 << 3);
                    nb_avail += if silence { 0 } else { adjust };
                    self.vbr_reservoir = 0;
                }
            }
            nb_compressed = nb_compressed.min(nb_avail);
            enc.shrink(nb_compressed as usize);
        }
        let nbytes = nb_compressed as usize;
        // Bit allocation
        let mut bits = ((nbytes as i32) << 3 << 3) - enc.tell_frac() as i32 - 1;
        let anti_collapse_rsv = if is_transient && LM >= 2 && bits >= ((LM as i32 + 2) << 3) { 1 << 3 } else { 0 };
        bits -= anti_collapse_rsv;
        let mut ea = EncAlloc {
            enc: &mut enc,
            prev: self.last_coded_bands as i32,
            signal_bandwidth: if an_info.valid {
                let c = ch as i32;
                let min_bw = if equiv_rate < 32000 * c {
                    13
                } else if equiv_rate < 48000 * c {
                    16
                } else if equiv_rate < 60000 * c {
                    18
                } else if equiv_rate < 80000 * c {
                    19
                } else {
                    20
                };
                an_info.bandwidth.max(min_bw)
            } else {
                end as i32 - 1
            },
            intensity: self.intensity,
            dual_stereo,
        };
        let alloc = crate::rate::compute_allocation(start, end, &offsets, &cap, alloc_trim, bits, ch, LM, &mut ea);
        self.intensity = alloc.intensity;
        let dual_stereo = alloc.dual_stereo;
        dbg.i("pulses", &alloc.pulses);
        dbg.i("fine_quant", &alloc.fine_quant);
        dbg.i("fine_priority", &alloc.fine_priority);
        dbg.one("balance", alloc.balance);
        dbg.one("codedBands", alloc.coded_bands as i32);
        dbg.one("bits", bits);
        if self.last_coded_bands != 0 {
            let lcb = self.last_coded_bands;
            self.last_coded_bands = (lcb + 1).min((lcb.max(1) - 1).max(alloc.coded_bands));
        } else {
            self.last_coded_bands = alloc.coded_bands;
        }
        quant_fine_energy(ch, start, end, &mut self.old_band_e, &mut error, &alloc.fine_quant, &mut enc);
        let mut x = an.x;
        crate::enc_bands::quant_all_bands(
            ch,
            start,
            end,
            &mut x,
            &an.band_e,
            &alloc.pulses,
            is_transient,
            self.spread_decision as usize,
            dual_stereo,
            self.intensity,
            &tf_res,
            (nbytes as i32) * (8 << 3) - anti_collapse_rsv,
            alloc.balance,
            &mut enc,
            LM as i32,
            alloc.coded_bands,
            self.complexity,
            &mut self.rng,
        );
        if anti_collapse_rsv > 0 {
            enc.bits((self.consec_transient < 2) as u32, 1);
        }
        let bits_left = (nbytes * 8) as i32 - enc.tell();
        quant_energy_finalise(
            ch,
            start,
            end,
            &mut self.old_band_e,
            &mut error,
            &alloc.fine_quant,
            &alloc.fine_priority,
            bits_left,
            &mut enc,
        );
        // C clears the whole array (OPUS_CLEAR after quant_fine_energy), so bands
        // at or above `end` carry no stale error into a later wider frame.
        self.energy_error = [0.0; 2 * NB_EBANDS];
        for c in 0..ch {
            for i in start..end {
                let e = error[i + c * NB_EBANDS];
                self.energy_error[i + c * NB_EBANDS] = max32(-0.5f32, ming(0.5f32, e));
            }
        }
        if silence {
            self.old_band_e = [-28.0; 2 * NB_EBANDS];
        }
        self.pf.period = pf.pitch_index;
        self.pf.gain = pf.gain1;
        self.pf.tapset = tapset_decision;
        // State updates (non-transient frame).
        if !is_transient {
            self.old_log_e2 = self.old_log_e;
            self.old_log_e = self.old_band_e;
        } else {
            for i in 0..2 * NB_EBANDS {
                self.old_log_e[i] = ming(self.old_log_e[i], self.old_band_e[i]);
            }
        }
        if cc == 2 && ch == 1 {
            self.old_band_e.copy_within(0..NB_EBANDS, NB_EBANDS);
        }
        // In case `start` or `end` change between frames: bands outside restart from silence.
        for c in 0..cc {
            for i in 0..start {
                self.old_band_e[c * NB_EBANDS + i] = 0.0;
                self.old_log_e[c * NB_EBANDS + i] = -28.0;
                self.old_log_e2[c * NB_EBANDS + i] = -28.0;
            }
            for i in end..NB_EBANDS {
                self.old_band_e[c * NB_EBANDS + i] = 0.0;
                self.old_log_e[c * NB_EBANDS + i] = -28.0;
                self.old_log_e2[c * NB_EBANDS + i] = -28.0;
            }
        }
        if is_transient || transient_got_disabled {
            self.consec_transient += 1;
        } else {
            self.consec_transient = 0;
        }
        self.rng = enc.rng();
        enc.done();
        self.last_tell = enc.tell();
        enc.bytes()[..nbytes].to_vec()
    }
}

/// `stereo_fade` (float build, 48 kHz): narrows the stereo image, fading from
/// width `g1` to `g2` over the overlap and holding `g2` afterwards.
fn stereo_fade(buf: &mut [f32], g1: f32, g2: f32) {
    let frame = buf.len() / 2;
    let g1 = 1.0f32 - g1;
    let g2 = 1.0f32 - g2;
    for i in 0..frame {
        let diff0 = 0.5f32 * (buf[2 * i] - buf[2 * i + 1]);
        let g = if i < OVERLAP {
            let w = WINDOW[i];
            let w = w * w;
            (w * g2) + (1.0f32 - w) * g1
        } else {
            g2
        };
        let diff = g * diff0;
        buf[2 * i] -= diff;
        buf[2 * i + 1] += diff;
    }
}

/// Hybrid input of `encode_core`: the range coder holds the SILK frame already.
struct HybridIn {
    /// `None`: a fresh range coder (CELT prefill frame of a hybrid stream)
    enc: Option<RangeEncoder>,
}

/// `gain_fade` of the Opus layer (float build, 48 kHz): crossfades the gain
/// `g1` -> `g2` over the CELT overlap, then holds `g2`.
fn gain_fade(buf: &mut [f32], g1: f32, g2: f32, channels: usize) {
    let frame = buf.len() / channels;
    for i in 0..frame {
        let g = if i < OVERLAP {
            let w = WINDOW[i];
            let w = w * w;
            (w * g2) + (1.0f32 - w) * g1
        } else {
            g2
        };
        for c in 0..channels {
            buf[i * channels + c] *= g;
        }
    }
}

/// `hysteresis_decision` (float build).
fn hysteresis_decision(val: f32, thresholds: &[f32], hysteresis: &[f32], prev: i32) -> i32 {
    let n = thresholds.len() as i32;
    let mut i = 0i32;
    while i < n {
        if val < thresholds[i as usize] {
            break;
        }
        i += 1;
    }
    if i > prev && val < thresholds[prev as usize] + hysteresis[prev as usize] {
        i = prev;
    }
    if i < prev && val > thresholds[prev as usize - 1] - hysteresis[prev as usize - 1] {
        i = prev;
    }
    i
}

/// `stereo_analysis` (float build): true selects L/R ("dual stereo").
fn stereo_analysis(x: &[f32], lm: usize, n0: usize) -> bool {
    const EPSILON: f32 = 1e-15f32;
    let (mut sum_lr, mut sum_ms) = (EPSILON, EPSILON);
    for i in 0..13 {
        for j in (EBANDS[i] as usize) << lm..(EBANDS[i + 1] as usize) << lm {
            let l = x[j];
            let r = x[n0 + j];
            let m = l + r;
            let s = l - r;
            sum_lr += l.abs() + r.abs();
            sum_ms += m.abs() + s.abs();
        }
    }
    sum_ms *= 0.707107f32;
    let mut thetas = 13;
    // We don't need thetas for lower bands with LM<=1.
    if lm <= 1 {
        thetas -= 8;
    }
    let e13 = (EBANDS[13] as i32) << (lm + 1);
    (e13 + thetas) as f32 * sum_ms > e13 as f32 * sum_lr
}

/// `alloc_trim_analysis` (float build), no analysis info, no surround.
#[allow(clippy::too_many_arguments)]
fn alloc_trim_analysis(
    c: usize,
    x: &[f32],
    band_log_e: &[f32],
    end: usize,
    lm: usize,
    n0: usize,
    stereo_saving: &mut f32,
    tf_estimate: f32,
    intensity: i32,
    equiv_rate: i32,
    tonality_slope: Option<f32>,
) -> i32 {
    let mut trim = 5.0f32;
    if equiv_rate < 64000 {
        trim = 4.0f32;
    } else if equiv_rate < 80000 {
        let frac = (equiv_rate - 64000) >> 10;
        trim = 4.0f32 + (1.0f32 / 16.0f32) * frac as f32;
    }
    if c == 2 {
        let band = |i: usize| {
            let lo = (EBANDS[i] as usize) << lm;
            let hi = (EBANDS[i + 1] as usize) << lm;
            crate::mathops::celt_inner_prod(&x[lo..hi], &x[n0 + lo..n0 + hi])
        };
        let mut sum = 0.0f32;
        for i in 0..8 {
            sum += band(i);
        }
        sum *= 0.125f32;
        sum = ming(1.0f32, sum.abs());
        let mut min_xc = sum;
        for i in 8..intensity.max(8) as usize {
            min_xc = ming(min_xc, band(i).abs());
        }
        min_xc = ming(1.0f32, min_xc.abs());
        let log_xc = celt_log2(1.001f32 - sum * sum);
        let log_xc2 = max32(0.5f32 * log_xc, celt_log2(1.001f32 - min_xc * min_xc));
        trim += max32(-4.0f32, 0.75f32 * log_xc);
        *stereo_saving = ming(*stereo_saving + 0.25f32, -(0.5f32 * log_xc2));
    }
    let mut diff = 0.0f32;
    for ch in 0..c {
        for i in 0..end - 1 {
            diff += band_log_e[i + ch * NB_EBANDS] * (2 + 2 * i as i32 - end as i32) as f32;
        }
    }
    diff /= (c * (end - 1)) as f32;
    let t = (diff + 1.0f32) / 6.0f32;
    let t = if t < 2.0 { t } else { 2.0 };
    let t = if t > -2.0 { t } else { -2.0 };
    trim -= t;
    trim -= 0.0f32; // surround_trim
    trim -= 2.0f32 * tf_estimate;
    if let Some(sl) = tonality_slope {
        let v = 2.0f32 * (sl + 0.05f32);
        trim -= max32(-2.0f32, ming(2.0f32, v));
    }
    let idx = floor_i32(0.5f32 + trim);
    idx.clamp(0, 10)
}

/// Encoder side of the allocation symbols (`encode=1` branches of rate.c).
pub struct EncAlloc<'a> {
    pub enc: &'a mut RangeEncoder,
    pub prev: i32,
    pub signal_bandwidth: i32,
    pub intensity: i32,
    pub dual_stereo: bool,
}

impl crate::rate::AllocIo for EncAlloc<'_> {
    fn skip(&mut self, j: usize, coded_bands: usize, start: usize, band_bits: i32, band_width: i32, lm: i32) -> bool {
        let depth_threshold = if coded_bands > 17 {
            if (j as i32) < self.prev {
                7
            } else {
                9
            }
        } else {
            0
        };
        if coded_bands <= start + 2
            || (band_bits > ((depth_threshold * band_width) << lm << 3) >> 4 && j as i32 <= self.signal_bandwidth)
        {
            self.enc.bit_logp(true, 1);
            true
        } else {
            self.enc.bit_logp(false, 1);
            false
        }
    }
    fn intensity(&mut self, intensity: &mut i32, coded_bands: usize, start: usize) {
        *intensity = (*intensity).min(coded_bands as i32);
        self.enc.uint((*intensity - start as i32) as u32, (coded_bands + 1 - start) as u32);
    }
    fn dual_stereo(&mut self, dual_stereo: &mut bool) {
        self.enc.bit_logp(*dual_stereo, 1);
    }
    fn intensity_in(&self) -> i32 {
        self.intensity
    }
    fn dual_stereo_in(&self) -> bool {
        self.dual_stereo
    }
}

/// `quant_fine_energy` (float build), mono, `prev_quant == NULL`.
/// `quant_fine_energy` (float build), `prev_quant == NULL`, `c` channels.
pub fn quant_fine_energy(
    c: usize,
    start: usize,
    end: usize,
    old: &mut [f32],
    error: &mut [f32],
    extra_quant: &[i32],
    enc: &mut RangeEncoder,
) {
    for i in start..end {
        let eq = extra_quant[i];
        if eq <= 0 {
            continue;
        }
        let extra = 1i32 << eq;
        if enc.tell() + c as i32 * eq > (enc.storage() * 8) as i32 {
            continue;
        }
        for ch in 0..c {
            let k = i + ch * NB_EBANDS;
            let mut q2 = floor_i32((error[k] * 1.0f32 + 0.5f32) * extra as f32);
            if q2 > extra - 1 {
                q2 = extra - 1;
            }
            if q2 < 0 {
                q2 = 0;
            }
            enc.bits(q2 as u32, eq as u32);
            let offset = fine_offset(q2, eq);
            old[k] += offset;
            error[k] -= offset;
        }
    }
}

/// `quant_energy_finalise` (float build), `c` channels.
#[allow(clippy::too_many_arguments)]
pub fn quant_energy_finalise(
    c: usize,
    start: usize,
    end: usize,
    old: &mut [f32],
    error: &mut [f32],
    fine_quant: &[i32],
    fine_priority: &[i32],
    mut bits_left: i32,
    enc: &mut RangeEncoder,
) {
    for prio in 0..2 {
        let mut i = start;
        while i < end && bits_left >= c as i32 {
            if fine_quant[i] >= 8 || fine_priority[i] != prio {
                i += 1;
                continue;
            }
            for ch in 0..c {
                let k = i + ch * NB_EBANDS;
                let q2 = if error[k] < 0.0 { 0 } else { 1 };
                enc.bits(q2 as u32, 1);
                let offset = finalise_offset(q2, fine_quant[i]);
                old[k] += offset;
                error[k] -= offset;
                bits_left -= 1;
            }
            i += 1;
        }
    }
}

/// The prefilter's `before[c] = sum |pre[c][max_period..][i]|` and `after[c] =
/// sum |out[c][OVERLAP..][i]|`, `i < n`: each a sequential sum in index order as
/// in libopus, computed in one loop so the CPU overlaps the 2-4 chains.
fn abs_sums(pre: &[Vec<f32>], outs: &[Vec<f32>], max_period: usize, n: usize, ch: usize) -> ([f32; 2], [f32; 2]) {
    let (mut before, mut after) = ([0.0f32; 2], [0.0f32; 2]);
    if ch == 2 {
        let (b0, b1) = (&pre[0][max_period..max_period + n], &pre[1][max_period..max_period + n]);
        let (a0, a1) = (&outs[0][OVERLAP..OVERLAP + n], &outs[1][OVERLAP..OVERLAP + n]);
        for i in 0..n {
            before[0] += b0[i].abs();
            after[0] += a0[i].abs();
            before[1] += b1[i].abs();
            after[1] += a1[i].abs();
        }
    } else {
        let (b0, a0) = (&pre[0][max_period..max_period + n], &outs[0][OVERLAP..OVERLAP + n]);
        for i in 0..n {
            before[0] += b0[i].abs();
            after[0] += a0[i].abs();
        }
    }
    (before, after)
}

/// Prefilter state carried between frames.
pub struct PfState {
    pub period: i32,
    pub gain: f32,
    pub tapset: usize,
}

pub struct PfResult {
    pub pf_on: bool,
    pub pitch_index: i32,
    pub gain1: f32,
    pub qg: i32,
}

/// Out-of-place `comb_filter`: `y[..n]` from `x[xoff..]` (history before `xoff`).
#[allow(clippy::too_many_arguments)]
fn comb_filter_oop(
    y: &mut [f32],
    x: &[f32],
    xoff: usize,
    t0: i32,
    t1: i32,
    n: usize,
    g0: f32,
    g1: f32,
    tapset0: usize,
    tapset1: usize,
) {
    use crate::tables::COMB_GAINS as GAINS;
    let mut overlap = OVERLAP.min(n);
    if g0 == 0.0 && g1 == 0.0 {
        y[..n].copy_from_slice(&x[xoff..xoff + n]);
        return;
    }
    let t0 = t0.max(15) as isize;
    let t1 = t1.max(15) as isize;
    let g00 = g0 * GAINS[tapset0][0];
    let g01 = g0 * GAINS[tapset0][1];
    let g02 = g0 * GAINS[tapset0][2];
    let g10 = g1 * GAINS[tapset1][0];
    let g11 = g1 * GAINS[tapset1][1];
    let g12 = g1 * GAINS[tapset1][2];
    let xi = |i: isize| x[(xoff as isize + i) as usize];
    let mut x1 = xi(-t1 + 1);
    let mut x2 = xi(-t1);
    let mut x3 = xi(-t1 - 1);
    let mut x4 = xi(-t1 - 2);
    if g0 == g1 && t0 == t1 && tapset0 == tapset1 {
        overlap = 0;
    }
    let mut i = 0usize;
    while i < overlap {
        let ii = i as isize;
        let x0 = xi(ii - t1 + 2);
        let f = WINDOW[i] * WINDOW[i];
        y[i] = xi(ii)
            + ((1.0f32 - f) * g00) * xi(ii - t0)
            + ((1.0f32 - f) * g01) * (xi(ii - t0 + 1) + xi(ii - t0 - 1))
            + ((1.0f32 - f) * g02) * (xi(ii - t0 + 2) + xi(ii - t0 - 2))
            + (f * g10) * x2
            + (f * g11) * (x1 + x3)
            + (f * g12) * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
        i += 1;
    }
    if g1 == 0.0 {
        let rest = n - overlap;
        y[overlap..n].copy_from_slice(&x[xoff + overlap..xoff + overlap + rest]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::stock_x86::active() {
        crate::stock_x86::comb_filter_const(&mut y[i..], x, xoff + i, t1 as usize, n - i, g10, g11, g12);
        return;
    }
    let mut x4 = xi(i as isize - t1 - 2);
    let mut x3 = xi(i as isize - t1 - 1);
    let mut x2 = xi(i as isize - t1);
    let mut x1 = xi(i as isize - t1 + 1);
    for k in i..n {
        let kk = k as isize;
        let x0 = xi(kk - t1 + 2);
        y[k] = xi(kk) + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// `compute_vbr` (float build, no analysis info, no surround mask, no LFE).
#[allow(clippy::too_many_arguments)]
fn compute_vbr(
    base_target: i32,
    lm: usize,
    bitrate: i32,
    last_coded_bands: usize,
    c: usize,
    intensity: i32,
    constrained: bool,
    stereo_saving: f32,
    tot_boost: i32,
    tf_estimate: f32,
    pitch_change: bool,
    max_depth: f32,
    temporal_vbr: f32,
    analysis: Option<(f32, f32)>,
    dbg: &Dbg,
) -> i32 {
    dbg.f("vbr_tvbr", &[temporal_vbr]);
    dbg.f("vbr_tf", &[tf_estimate]);
    dbg.one("vbr_bitrate", bitrate);
    dbg.one("vbr_tot_boost", tot_boost);
    let coded_bands = if last_coded_bands != 0 { last_coded_bands } else { NB_EBANDS };
    let mut coded_bins = (EBANDS[coded_bands] as i32) << lm;
    if c == 2 {
        coded_bins += (EBANDS[(intensity as usize).min(coded_bands)] as i32) << lm;
    }
    let mut target = base_target;
    if let Some((activity, _)) = analysis {
        if activity < 0.4f32 {
            target -= (((coded_bins << 3) as f32) * (0.4f32 - activity)) as i32;
        }
    }
    if c == 2 {
        let csb = (intensity as usize).min(coded_bands);
        let dof = ((EBANDS[csb] as i32) << lm) - csb as i32;
        // Maximum fraction of the bits we can save if the signal is mono.
        let max_frac = (0.8f32 * dof as f32) / coded_bins as f32;
        let saving = ming(stereo_saving, 1.0f32);
        let a = max_frac * target as f32;
        let b = (saving - 0.1f32) * ((dof << 3) as f32);
        target -= (if a < b { a } else { b }) as i32;
    }
    // Boost according to dynalloc (minus the average), then the transient boost.
    target += tot_boost - (19 << lm);
    target += ((tf_estimate - 0.044f32) * target as f32) as i32;
    if let Some((_, tonality)) = analysis {
        // Tonality boost (compensating for the average).
        let tonal = max32(0.0f32, tonality - 0.15f32) - 0.12f32;
        let mut tonal_target = target + ((((coded_bins << 3) as f32) * 1.2f32) * tonal) as i32;
        if pitch_change {
            tonal_target += (((coded_bins << 3) as f32) * 0.8f32) as i32;
        }
        target = tonal_target;
    }
    {
        let bins = (EBANDS[NB_EBANDS - 2] as i32) << lm;
        let mut floor_depth = (((c as i32 * bins) << 3) as f32 * max_depth) as i32;
        floor_depth = floor_depth.max(target >> 2);
        target = target.min(floor_depth);
    }
    if constrained {
        target = base_target + (0.67f32 * (target - base_target) as f32) as i32;
    }
    if tf_estimate < 0.2f32 {
        let amount = 0.0000031f32 * (0.max(32000.min(96000 - bitrate))) as f32;
        let tvbr_factor = temporal_vbr * amount;
        target += (tvbr_factor * target as f32) as i32;
    }
    dbg.one("vbr_pre_double", target);
    target.min(2 * base_target)
}

/// `patch_transient_decision`.
fn patch_transient_decision(new_e: &[f32], old_e: &[f32], start: usize, end: usize, c: usize) -> bool {
    let mut spread_old = [0.0f32; 26];
    if c == 1 {
        spread_old[start] = old_e[start];
        for i in start + 1..end {
            spread_old[i] = max32(spread_old[i - 1] - 1.0f32, old_e[i]);
        }
    } else {
        spread_old[start] = max32(old_e[start], old_e[start + NB_EBANDS]);
        for i in start + 1..end {
            spread_old[i] = max32(spread_old[i - 1] - 1.0f32, max32(old_e[i], old_e[i + NB_EBANDS]));
        }
    }
    for i in (start..end - 1).rev() {
        spread_old[i] = max32(spread_old[i], spread_old[i + 1] - 1.0f32);
    }
    let mut mean_diff = 0.0f32;
    for ch in 0..c {
        for i in start.max(2)..end - 1 {
            let x1 = max32(0.0, new_e[i + ch * NB_EBANDS]);
            let x2 = max32(0.0, spread_old[i]);
            mean_diff += max32(0.0, x1 - x2);
        }
    }
    mean_diff /= (c * (end - 1 - start.max(2))) as f32;
    mean_diff > 1.0f32
}

/// `compute_equiv_rate` once the mode is known (CELT-only or SILK/hybrid).
fn compute_equiv_rate_mode(
    bitrate: i32,
    channels: i32,
    frame_rate: i32,
    vbr: bool,
    celt: bool,
    complexity: i32,
) -> i32 {
    use crate::opus_layer::{compute_equiv_rate, EquivMode};
    compute_equiv_rate(
        bitrate,
        channels,
        frame_rate,
        vbr,
        if celt { EquivMode::Celt } else { EquivMode::Silk },
        complexity,
    )
}

#[cfg(test)]
mod tone_tests {
    use super::*;

    /// `tone_detect` through the combined pass equals the one-call-per-delay original.
    #[test]
    fn tone_detect_matches_per_delay_calls() {
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for len in [240usize, 480, 960, 1920] {
            for trial in 0..60 {
                let f1 = 0.003 + 0.2 * rnd().abs();
                let noise = [0.0, 0.001, 0.05, 0.5][trial % 4];
                let x: Vec<f32> = (0..len).map(|i| (i as f32 * f1).sin() * 3000.0 + noise * rnd() * 3000.0).collect();
                // reference: scalar per-delay calls
                let mut delay = 1usize;
                let mut r = tone_lpc(&x, delay);
                while delay <= 16 {
                    let again = match r {
                        None => true,
                        Some(l) => l[0] > 1.0f32 && l[1] < 0.0,
                    };
                    if !again {
                        break;
                    }
                    delay *= 2;
                    r = tone_lpc(&x, delay);
                }
                let want = match r {
                    Some(l) if ((l[0] * l[0]) as f64 + 3.999999f64 * l[1] as f64) < 0.0 => {
                        (((0.5f32 * l[0]) as f64).acos() / delay as f64) as f32
                    }
                    _ => -1.0,
                };
                let got = tone_detect(&x).0;
                assert_eq!(got.to_bits(), want.to_bits(), "len {len} trial {trial}");
                // and every delay's sums, directly
                for (k, (a, b, c)) in tone_sums_multi(&x).iter().enumerate() {
                    let d = TONE_DELAYS[k];
                    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
                    for i in 0..len - 2 * d {
                        r00 += x[i] * x[i];
                        r01 += x[i] * x[i + d];
                        r02 += x[i] * x[i + 2 * d];
                    }
                    assert_eq!((a.to_bits(), b.to_bits(), c.to_bits()), (r00.to_bits(), r01.to_bits(), r02.to_bits()));
                }
            }
        }
    }
}

#[cfg(test)]
mod tone_tests_avx2 {
    #[cfg(target_arch = "x86_64")]
    use super::*;

    /// The shared-lane AVX2 sums equal `tone_lpc`'s per-delay scalar sums bit for bit,
    /// and `tone_detect` gives the same result through either path.
    #[test]
    fn tone_sums_avx2_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !crate::cpu::avx2() {
                return;
            }
            let mut seed = 21u32;
            for (t, len) in [120usize, 240, 480, 1080, 1080, 1080, 600].into_iter().cycle().take(300).enumerate() {
                let f = 0.001 + 0.5 * (t as f32 / 300.0);
                let x: Vec<f32> = (0..len)
                    .map(|i| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        let noise = ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * [1e-3f32, 0.3, 1.0][t % 3];
                        (f * i as f32).sin() * 1e4 + noise * 1e4
                    })
                    .collect();
                let sums = unsafe { tone_sums_avx2(&x) };
                for (k, &(a, b, c)) in sums.iter().enumerate() {
                    let d = 1usize << k;
                    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
                    for i in 0..len - 2 * d {
                        r00 += x[i] * x[i];
                        r01 += x[i] * x[i + d];
                        r02 += x[i] * x[i + 2 * d];
                    }
                    assert_eq!(
                        (a.to_bits(), b.to_bits(), c.to_bits()),
                        (r00.to_bits(), r01.to_bits(), r02.to_bits()),
                        "len {len} delay {d}"
                    );
                }
            }
        }
    }
}
