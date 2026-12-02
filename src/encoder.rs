//! CELT-only Opus encoder, byte-identical with plain-C float libopus
//! (`OPUS_APPLICATION_RESTRICTED_LOWDELAY`, see docs/ENCODER_PLAN.md).
//!
//! Work in progress: milestone 1 (mono, complexity 0, CBR, 20 ms).

use crate::mathops::celt_sqrt;
use crate::mdct::mdct_forward;
use crate::modes::{PREEMPH, WINDOW};
use crate::tables::{EBANDS, EMEANS, NB_EBANDS};

pub const OVERLAP: usize = 120;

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

/// `dc_reject` (float build, mono): 3 Hz high-pass on 48 kHz input.
pub fn dc_reject_mono(input: &[f32], out: &mut [f32], hp_mem: &mut f32) {
    let coef: f32 = 6.3f32 * 3.0f32 / 48000.0f32;
    let coef2: f32 = 1.0f32 - coef;
    const VERY_SMALL: f32 = 1e-30;
    let mut m0 = *hp_mem;
    for (o, &x) in out.iter_mut().zip(input) {
        *o = x - m0;
        m0 = coef * x + VERY_SMALL + coef2 * m0;
    }
    *hp_mem = m0;
}

/// `compute_band_energies` (float build) for one channel, `lm` = log2(M).
pub fn compute_band_energies(x: &[f32], band_e: &mut [f32], end: usize, lm: usize) {
    for i in 0..end {
        let lo = (EBANDS[i] as usize) << lm;
        let hi = (EBANDS[i + 1] as usize) << lm;
        let mut xy = 0.0f32;
        for &v in &x[lo..hi] {
            xy += v * v;
        }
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

/// Front-end output of one frame (mono, long blocks).
pub struct Analysis {
    pub freq: Vec<f32>,
    pub band_e: [f32; NB_EBANDS],
    pub band_log_e: [f32; NB_EBANDS],
    pub x: Vec<f32>,
}

/// Mono CELT front end: `pcm` is the dc-rejected frame (48 kHz, [-1,1]).
pub struct Frontend {
    preemph_mem: f32,
    in_mem: [f32; OVERLAP],
    overlap_max: f32,
}

impl Default for Frontend {
    fn default() -> Self {
        Self::new()
    }
}

impl Frontend {
    pub fn new() -> Self {
        Frontend { preemph_mem: 0.0, in_mem: [0.0; OVERLAP], overlap_max: 0.0 }
    }

    /// Returns (analysis, silence).
    pub fn analyze(&mut self, pcm: &[f32], lm: usize, dbg: &Dbg) -> (Analysis, bool) {
        let n = pcm.len();
        let m = 1usize << lm;
        debug_assert_eq!(n, 120 * m);
        // Silence detection (celt_maxabs16 over both parts).
        let maxabs = |s: &[f32]| {
            let (mut mx, mut mn) = (0.0f32, 0.0f32);
            for &v in s {
                mx = if v > mx { v } else { mx };
                mn = if v < mn { v } else { mn };
            }
            if mx > -mn { mx } else { -mn }
        };
        let mut sample_max = maxabs(&pcm[..n - OVERLAP]);
        if self.overlap_max > sample_max {
            sample_max = self.overlap_max;
        }
        self.overlap_max = maxabs(&pcm[n - OVERLAP..]);
        if self.overlap_max > sample_max {
            sample_max = self.overlap_max;
        }
        let silence = sample_max <= 1.0f32 / (1u32 << 24) as f32;

        // Pre-emphasis into in[overlap..], history into in[..overlap].
        let mut inb = vec![0.0f32; n + OVERLAP];
        let coef0 = PREEMPH;
        let mut mm = self.preemph_mem;
        for i in 0..n {
            let x = pcm[i] * 32768.0f32;
            inb[OVERLAP + i] = x - mm;
            mm = coef0 * x;
        }
        self.preemph_mem = mm;
        inb[..OVERLAP].copy_from_slice(&self.in_mem);
        // Prefilter with zero gain is a plain copy at complexity 0.
        self.in_mem.copy_from_slice(&inb[n..n + OVERLAP]);
        dbg.f("in", &inb);

        let mut freq = vec![0.0f32; n];
        mdct_forward(&inb, &mut freq, 3 - lm, 1);
        dbg.f("freq", &freq);
        let mut band_e = [0.0f32; NB_EBANDS];
        compute_band_energies(&freq, &mut band_e, NB_EBANDS, lm);
        let mut band_log_e = [0.0f32; NB_EBANDS];
        amp2_log2(NB_EBANDS, NB_EBANDS, &band_e, &mut band_log_e);
        dbg.f("bandE", &band_e);
        dbg.f("bandLogE", &band_log_e);
        let mut x = vec![0.0f32; n];
        normalise_bands(&freq, &mut x, &band_e, NB_EBANDS, lm);
        dbg.f("X", &x);
        let _ = WINDOW.len();
        (Analysis { freq, band_e, band_log_e, x }, silence)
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
        if t1 < t3 { min(t2, t3) } else { min(t4, t1) }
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
fn maxg(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
#[inline]
fn ming(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// Output of `dynalloc_analysis`.
pub struct Dynalloc {
    pub offsets: [i32; NB_EBANDS],
    pub importance: [i32; NB_EBANDS],
    pub spread_weight: [i32; NB_EBANDS],
    pub max_depth: f32,
    pub tot_boost: i32,
}

/// `dynalloc_analysis` for mono, CBR, no surround mask / analysis / tone
/// compensation (toneishness <= .98), `lsb_depth` 24.
pub fn dynalloc_analysis(
    band_log_e: &[f32],
    band_log_e2: &[f32],
    _old_band_e: &[f32], // only used for LM == 0 (M2)
    lm: usize,
    effective_bytes: i32,
    is_transient: bool,
) -> Dynalloc {
    use crate::modes::LOGN;
    let end = NB_EBANDS;
    let mut d = Dynalloc {
        offsets: [0; NB_EBANDS],
        importance: [0; NB_EBANDS],
        spread_weight: [0; NB_EBANDS],
        max_depth: -31.9f32,
        tot_boost: 0,
    };
    let mut noise_floor = [0.0f32; NB_EBANDS];
    for i in 0..end {
        let ii = (i + 5) as f32;
        noise_floor[i] = 0.0625f32 * (LOGN[i] as f32) + 0.5f32 + ((9 - 24) as f32) - EMEANS[i]
            + 0.0062f32 * ii * ii;
    }
    for i in 0..end {
        d.max_depth = maxg(d.max_depth, band_log_e[i] - noise_floor[i]);
    }
    {
        let mut mask = [0.0f32; NB_EBANDS];
        let mut sig = [0.0f32; NB_EBANDS];
        for i in 0..end {
            mask[i] = band_log_e[i] - noise_floor[i];
        }
        sig[..end].copy_from_slice(&mask[..end]);
        for i in 1..end {
            mask[i] = maxg(mask[i], mask[i - 1] - 2.0f32);
        }
        for i in (0..end - 1).rev() {
            mask[i] = maxg(mask[i], mask[i + 1] - 3.0f32);
        }
        for i in 0..end {
            let smr = sig[i] - maxg(maxg(0.0, d.max_depth - 12.0f32), mask[i]);
            let shift = ((-((0.5f32 + smr) as f64).floor() as i32).max(0)).min(5);
            d.spread_weight[i] = 32 >> shift;
        }
    }
    if effective_bytes >= 30 + 5 * lm as i32 {
        let mut follower = [0.0f32; NB_EBANDS];
        let mut last = 0usize;
        let b3 = &band_log_e2[..end];
        let f = &mut follower;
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
            f[i] = maxg(f[i], median_of_5(&b3[i - 2..]) - offset);
        }
        let tmp = median_of_3(&b3[0..]) - offset;
        f[0] = maxg(f[0], tmp);
        f[1] = maxg(f[1], tmp);
        let tmp = median_of_3(&b3[end - 3..]) - offset;
        f[end - 2] = maxg(f[end - 2], tmp);
        f[end - 1] = maxg(f[end - 1], tmp);
        for i in 0..end {
            f[i] = maxg(f[i], noise_floor[i]);
        }
        for i in 0..end {
            f[i] = maxg(0.0, band_log_e[i] - f[i]);
        }
        // surround_dynalloc is all zero: max(follower, 0) is a no-op here.
        for i in 0..end {
            d.importance[i] =
                (0.5f32 + 13.0f32 * crate::mathops::celt_exp2(ming(f[i], 4.0f32))).floor() as i32;
        }
        if !is_transient {
            for v in f.iter_mut() {
                *v = 0.5f32 * *v;
            }
        }
        for i in 0..end {
            if i < 8 {
                f[i] *= 2.0;
            }
            if i >= 12 {
                f[i] = 0.5f32 * f[i];
            }
        }
        let mut tot_boost = 0i32;
        for i in 0..end {
            f[i] = ming(f[i], 4.0f32);
            let width = ((EBANDS[i + 1] - EBANDS[i]) as i32) << lm;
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
            if (tot_boost + boost_bits) >> 3 >> 3 > 2 * effective_bytes / 3 {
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
